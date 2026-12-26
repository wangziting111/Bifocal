"""Lightweight neural heads for Bifocal operating on frozen PLM residue embeddings H(x) in R^{L x D}.

All three heads run in parallel on a single frozen PLM forward pass:
1. LinearCosineProjector (Global): LayerNorm(D) -> Linear(D, 256) -> L2-normalize.
2. GuidedTokenizer (H1, local geometry): LayerNorm(D) -> Conv1d(D, 128, k=7) -> ReLU -> Conv1d(128, 32, k=7),
   supervised via a learned 32x20 emission matrix to Foldseek 3Di states.
3. CorrespondenceTokenizer (H2, structural correspondence): Identical CNN architecture (13-residue receptive field),
   trained with bidirectional InfoNCE (cross-protein + r=6 local negatives), H1-H2 mutual information penalty,
   and codebook balance regularization.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _torch_load_cpu(path: str | Path) -> dict:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


class LinearCosineProjector(nn.Module):
    """Whole-protein projection from mean-pooled PLM features to unit-norm 256-d embeddings."""

    def __init__(self, input_dim: int = 1024, output_dim: int = 256, dropout: float = 0.0, **_unused):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self.cfg = {
            "arch": "linear",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "dropout": self.dropout,
        }
        self.projector = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Dropout(self.dropout),
            nn.Linear(self.input_dim, self.output_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(x), p=2, dim=-1)

    def forward(self, query: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        q = self.encode(query)
        c = self.encode(candidate)
        if q.ndim == 2 and c.ndim == 3:
            return (q.unsqueeze(1) * c).sum(dim=-1)
        return (q * c).sum(dim=-1)

class GuidedTokenizer(nn.Module):
    """H1: 3Di-guided two-layer 1D-CNN tokenizer (13-residue receptive field, 32 letters)."""

    def __init__(
        self,
        input_dim: int = 1024,
        cnn_channels: int = 128,
        num_tokens: int = 32,
        dropout: float = 0.0,
        architecture: str = "cnn13",
    ):
        super().__init__()
        if architecture != "cnn13":
            raise ValueError(f"Unsupported architecture {architecture!r}; expected 'cnn13'")
        self.input_dim = int(input_dim)
        self.cnn_channels = int(cnn_channels)
        self.num_tokens = int(num_tokens)
        self.dropout = float(dropout)
        self.architecture = architecture

        self.norm = nn.LayerNorm(self.input_dim)
        self.encoder = nn.Sequential(
            nn.Conv1d(self.input_dim, self.cnn_channels, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Conv1d(self.cnn_channels, self.num_tokens, kernel_size=7, padding=3),
        )
        self.token_to_3di_logits = nn.Parameter(torch.zeros(self.num_tokens, 20))

    def config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "cnn_channels": self.cnn_channels,
            "num_tokens": self.num_tokens,
            "dropout": self.dropout,
            "architecture": self.architecture,
        }

    def encode_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        squeeze = h.ndim == 2
        if squeeze:
            h = h.unsqueeze(0)
        logits = self.encoder(h.transpose(1, 2)).transpose(1, 2)
        return logits.squeeze(0) if squeeze else logits

    def encode_hard(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_logits(x).argmax(dim=-1).to(torch.uint8)

    def forward(self, x: torch.Tensor, temperature: float = 0.25) -> dict[str, torch.Tensor]:
        logits = self.encode_logits(x)
        soft = F.softmax(logits / temperature, dim=-1)
        hard = F.one_hot(soft.argmax(-1), self.num_tokens).to(soft.dtype)
        st = hard + soft - soft.detach()
        conditional = F.softmax(self.token_to_3di_logits.float(), dim=-1)
        p_3di = st.float() @ conditional
        return {
            "logits": logits,
            "soft": soft,
            "hard_code": soft.argmax(-1),
            "p_3di": p_3di,
        }


class CorrespondenceTokenizer(nn.Module):
    """H2: Correspondence-guided two-layer 1D-CNN tokenizer (13-residue receptive field, 32 letters)."""

    def __init__(
        self,
        input_dim: int = 1024,
        cnn_channels: int = 128,
        num_tokens: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.cnn_channels = int(cnn_channels)
        self.num_tokens = int(num_tokens)
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(self.input_dim)
        self.in_drop = nn.Dropout(self.dropout)
        self.encoder = nn.Sequential(
            nn.Conv1d(self.input_dim, self.cnn_channels, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Conv1d(self.cnn_channels, self.num_tokens, kernel_size=7, padding=3),
        )

    def config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "cnn_channels": self.cnn_channels,
            "num_tokens": self.num_tokens,
            "dropout": self.dropout,
        }

    def encode_logits(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
        h = self.in_drop(self.norm(x))
        logits = self.encoder(h.transpose(1, 2)).transpose(1, 2)
        return logits.squeeze(0) if squeeze else logits

    def encode_hard(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_logits(x).argmax(dim=-1).to(torch.uint8)


def load_global_checkpoint(path: str | Path, device: torch.device) -> tuple[LinearCosineProjector, dict]:
    ck = _torch_load_cpu(path)
    model = LinearCosineProjector(**ck["model_config"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, ck


def load_head1_checkpoint(path: str | Path, device: torch.device) -> tuple[GuidedTokenizer, dict]:
    ck = _torch_load_cpu(path)
    model = GuidedTokenizer(**ck["model_config"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, ck


def load_head2_checkpoint(path: str | Path, device: torch.device) -> tuple[CorrespondenceTokenizer, dict]:
    ck = _torch_load_cpu(path)
    model = CorrespondenceTokenizer(**ck["model_config"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, ck
