"""Unified streaming frozen PLM backbone runner (ProstT5, ProtT5-XL, ESM-2-650M, ESM-1b)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

BACKBONE_DIMS: dict[str, int] = {
    "prostt5": 1024,
    "prott5": 1024,
    "esm2": 1280,
    "esm1b": 1280,
}

BACKBONE_DTYPE_DESC: dict[str, str] = {
    "prostt5": "float16",
    "prott5": "float16",
    "esm2": "fp32_weights+fp16_amp+fp32_rope",
    "esm1b": "fp32_weights+fp16_amp+chunk1022_ov256",
}


def backbone_dtype_desc(backbone: str, device: torch.device) -> str:
    """Return the effective inference precision description for the active device."""
    if device.type != "cuda":
        return "fp32_cpu+chunk1022_ov256" if backbone == "esm1b" else "fp32_cpu"
    return BACKBONE_DTYPE_DESC[backbone]


def chunk_starts(length: int, max_len: int = 1022, overlap: int = 256) -> list[int]:
    if length <= max_len:
        return [0]
    step = max_len - overlap
    starts = [0]
    while starts[-1] + max_len < length:
        nxt = starts[-1] + step
        if nxt + max_len >= length:
            starts.append(length - max_len)
            break
        starts.append(nxt)
    return starts


def blend_weights(frag_len: int, start: int, total: int, overlap: int = 256) -> np.ndarray:
    w = np.ones(frag_len, dtype=np.float32)
    if start > 0:
        ramp = min(overlap, frag_len)
        w[:ramp] = np.linspace(1.0 / (ramp + 1), 1.0, ramp, dtype=np.float32)
    if start + frag_len < total:
        ramp = min(overlap, frag_len)
        w[-ramp:] = np.minimum(w[-ramp:], np.linspace(1.0, 1.0 / (ramp + 1), ramp, dtype=np.float32))
    return w


def batch_budget_for_len(backbone: str, slen: int, max_batch: int = 128) -> tuple[int, int]:
    """Length-aware token budget for 32 GB GPUs."""
    if backbone in ("prostt5", "prott5"):
        if slen > 1400:
            return 1, slen
        if slen > 900:
            return min(max_batch, 4), 4096
        if slen > 500:
            return min(max_batch, 16), 8192
        if slen > 250:
            return min(max_batch, 48), 12288
        return max_batch, 14336
    if backbone == "esm2":
        if slen > 1200:
            return 1, slen
        if slen > 800:
            return min(max_batch, 4), 4096
        if slen > 500:
            return min(max_batch, 16), 8192
        if slen > 250:
            return min(max_batch, 48), 12288
        return max_batch, 14336
    if slen > 700:
        return min(max_batch, 8), 6144
    if slen > 400:
        return min(max_batch, 24), 8192
    return min(max_batch, 64), 10240


def _enable_fp32_rotary_compat(model: nn.Module) -> None:
    for m in model.modules():
        inv_freq = getattr(m, "inv_freq", None)
        if isinstance(inv_freq, torch.Tensor):
            m.inv_freq = inv_freq.float()


def _load_esm1b_embedding_only(model_path: Path):
    """Load an ESM-1b checkpoint for embedding extraction without requiring a contact-regression file."""
    from esm import pretrained

    if model_path.is_file():
        try:
            model_data = torch.load(str(model_path), map_location="cpu", weights_only=False)
        except TypeError:
            model_data = torch.load(str(model_path), map_location="cpu")
        return pretrained.load_model_and_alphabet_core(model_path.stem, model_data, regression_data=None)
    return pretrained.load_model_and_alphabet(str(model_path))


class BackboneRunner:
    """Frozen PLM runner returning (L, D) FP32 residue hidden states."""

    def __init__(self, backbone: str, model_path: str | Path, device: torch.device):
        if backbone not in BACKBONE_DIMS:
            raise ValueError(f"Unsupported backbone {backbone!r}; expected one of {list(BACKBONE_DIMS)}")
        self.backbone = backbone
        self.model_path = Path(model_path)
        self.device = device
        self.dim = BACKBONE_DIMS[backbone]
        self._verified_once = False
        self._aa2fold_id: int | None = None

        t0 = time.time()
        if backbone in ("prostt5", "prott5"):
            import transformers
            from transformers import T5EncoderModel, T5Tokenizer
            transformers.logging.set_verbosity_error()
            self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_path), do_lower_case=False)
            if backbone == "prostt5":
                self._aa2fold_id = int(self.tokenizer.convert_tokens_to_ids("<AA2fold>"))
                assert self._aa2fold_id != self.tokenizer.unk_token_id, "Missing <AA2fold> token"
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            self.model = T5EncoderModel.from_pretrained(str(self.model_path), torch_dtype=dtype).to(device).eval()
            self.model.requires_grad_(False)
        elif backbone == "esm2":
            import transformers
            from transformers import AutoModel, AutoTokenizer
            transformers.logging.set_verbosity_error()
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), do_lower_case=False)
            self.model = AutoModel.from_pretrained(
                str(self.model_path), torch_dtype=torch.float32, add_pooling_layer=False
            ).to(device).eval()
            _enable_fp32_rotary_compat(self.model)
            self.model.requires_grad_(False)
        else:
            esm_model, alphabet = _load_esm1b_embedding_only(self.model_path)
            self.model = esm_model.eval().to(device)
            self.model.requires_grad_(False)
            self.batch_converter = alphabet.get_batch_converter(1022)
        self.load_s = time.time() - t0

    @torch.inference_mode()
    def forward_batch(self, seqs: list[str]) -> list[torch.Tensor]:
        use_amp = self.device.type == "cuda"
        if self.backbone == "prostt5":
            formatted = ["<AA2fold> " + " ".join(s) for s in seqs]
            tok = self.tokenizer(
                formatted, add_special_tokens=True, padding="longest", return_tensors="pt"
            )
            input_ids = tok["input_ids"].to(self.device, non_blocking=True)
            attn = tok["attention_mask"].to(self.device, non_blocking=True)
            hidden = self.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            outs = []
            for row, s in enumerate(seqs):
                length = len(s)
                if not self._verified_once or row == 0:
                    assert int(input_ids[row, 0].item()) == self._aa2fold_id
                    assert int(input_ids[row, length + 1].item()) == self.tokenizer.eos_token_id
                    self._verified_once = True
                outs.append(hidden[row, 1 : length + 1].float())
            return outs

        if self.backbone == "prott5":
            formatted = [" ".join(list(s)) for s in seqs]
            tok = self.tokenizer(formatted, add_special_tokens=True, padding="longest", return_tensors="pt")
            input_ids = tok["input_ids"].to(self.device, non_blocking=True)
            attn = tok["attention_mask"].to(self.device, non_blocking=True)
            hidden = self.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            outs = []
            for row, s in enumerate(seqs):
                length = len(s)
                if not self._verified_once or row == 0:
                    assert int(input_ids[row, length].item()) == self.tokenizer.eos_token_id
                    self._verified_once = True
                outs.append(hidden[row, :length].float())
            return outs

        if self.backbone == "esm2":
            tok = self.tokenizer(seqs, add_special_tokens=True, padding="longest", return_tensors="pt")
            input_ids = tok["input_ids"].to(self.device, non_blocking=True)
            attn = tok["attention_mask"].to(self.device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                hidden = self.model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            outs = []
            for row, s in enumerate(seqs):
                length = len(s)
                if not self._verified_once or row == 0:
                    assert int(input_ids[row, 0].item()) == self.tokenizer.cls_token_id
                    assert int(input_ids[row, length + 1].item()) == self.tokenizer.eos_token_id
                    self._verified_once = True
                outs.append(hidden[row, 1 : length + 1].float())
            return outs

        data = [(str(i), s) for i, s in enumerate(seqs)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            rep = self.model(tokens, repr_layers=[33], return_contacts=False)["representations"][33]
        return [rep[row, 1 : len(s) + 1].float() for row, s in enumerate(seqs)]

    @torch.inference_mode()
    def forward_single_chunked(self, seq: str, chunk_size: int = 2048, overlap: int = 256) -> torch.Tensor:
        length = len(seq)
        emb_sum = np.zeros((length, self.dim), dtype=np.float32)
        w_sum = np.zeros((length, 1), dtype=np.float32)
        for st in chunk_starts(length, max_len=chunk_size, overlap=overlap):
            end = min(st + chunk_size, length)
            sub = seq[st:end]
            h = self.forward_batch([sub])[0].cpu().numpy()
            w = blend_weights(len(sub), st, length, overlap=overlap)[:, None]
            emb_sum[st:end] += h * w
            w_sum[st:end] += w
        return torch.from_numpy(emb_sum / np.maximum(w_sum, 1e-6)).to(self.device)


@torch.inference_mode()
def heads_on_embedding(
    emb: torch.Tensor,
    global_model: nn.Module,
    head1: nn.Module,
    head2: nn.Module,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pooled_t = emb.mean(dim=0)
    g_fp16 = global_model.encode(pooled_t.unsqueeze(0))[0].half().cpu().numpy()
    pooled_np = pooled_t.cpu().numpy().astype(np.float32)
    z1 = head1.encode_hard(emb).cpu().numpy().astype(np.uint8)
    z2 = head2.encode_hard(emb).cpu().numpy().astype(np.uint8)
    return pooled_np, g_fp16, z1, z2


def encode_item_list(
    items_sorted_desc: list[tuple[int, str]],
    runner: BackboneRunner,
    global_model: nn.Module,
    head1: nn.Module,
    head2: nn.Module,
    device: torch.device,
    max_batch: int = 128,
    profile_every: int = 20,
    check_pause: Callable[[str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
    log_prefix: str = "",
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict]:
    """Stream-encode (idx, clean_seq) items sorted descending by length."""
    results: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    total_seqs = len(items_sorted_desc)
    total_res = sum(len(s) for _, s in items_sorted_desc)
    seq_by_idx = {u_i: s for u_i, s in items_sorted_desc}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    n_batches = n_oom_split = n_oom_chunked = prof_batches = done_seqs = done_res = 0
    prof_backbone = prof_heads = 0.0

    if runner.backbone == "esm1b":
        frags: list[tuple[int, int, str]] = []
        exp_chunks: dict[int, int] = {}
        for u_i, s in items_sorted_desc:
            sts = chunk_starts(len(s), max_len=1022, overlap=256)
            exp_chunks[u_i] = len(sts)
            for st in sts:
                frags.append((u_i, st, s[st : st + 1022]))
        frags.sort(key=lambda x: len(x[2]), reverse=True)
        long_sum: dict[int, np.ndarray] = {}
        long_w: dict[int, np.ndarray] = {}
        chunks_seen: dict[int, int] = {}

        def flush_e(b: list[tuple[int, int, str]]) -> None:
            nonlocal n_batches, n_oom_split, prof_backbone, prof_heads, prof_batches, done_seqs, done_res
            if not b:
                return
            if check_pause is not None:
                check_pause(f"{log_prefix}batch_{n_batches}")
            n_batches += 1
            do_prof = ((n_batches - 1) % profile_every == 0) and device.type == "cuda"
            seqs_b = [sub for _, _, sub in b]
            try:
                if do_prof:
                    torch.cuda.synchronize(device)
                    tb0 = time.perf_counter()
                embs = runner.forward_batch(seqs_b)
                if do_prof:
                    torch.cuda.synchronize(device)
                    prof_backbone += time.perf_counter() - tb0
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                n_oom_split += 1
                embs = [runner.forward_batch([sub])[0] for _, _, sub in b]
            if do_prof:
                torch.cuda.synchronize(device)
                tp0 = time.perf_counter()
            for (u_i, st, sub), chunk in zip(b, embs):
                if exp_chunks[u_i] == 1:
                    results[u_i] = heads_on_embedding(chunk, global_model, head1, head2)
                    done_seqs += 1
                    done_res += len(sub)
                else:
                    total_l = len(seq_by_idx[u_i])
                    if u_i not in long_sum:
                        long_sum[u_i] = np.zeros((total_l, runner.dim), dtype=np.float32)
                        long_w[u_i] = np.zeros(total_l, dtype=np.float32)
                        chunks_seen[u_i] = 0
                    w = blend_weights(len(sub), st, total_l, overlap=256)
                    long_sum[u_i][st : st + len(sub)] += chunk.cpu().numpy() * w[:, None]
                    long_w[u_i][st : st + len(sub)] += w
                    chunks_seen[u_i] += 1
                    if chunks_seen[u_i] == exp_chunks[u_i]:
                        merged = long_sum.pop(u_i) / np.maximum(long_w.pop(u_i)[:, None], 1e-6)
                        chunks_seen.pop(u_i)
                        results[u_i] = heads_on_embedding(
                            torch.from_numpy(merged).to(device), global_model, head1, head2
                        )
                        done_seqs += 1
                        done_res += total_l
            if do_prof:
                torch.cuda.synchronize(device)
                prof_heads += time.perf_counter() - tp0
                prof_batches += 1
            if check_pause is not None:
                check_pause(f"{log_prefix}after_batch_{n_batches}")

        batch_e: list[tuple[int, int, str]] = []
        batch_res = 0
        for pos, item in enumerate(frags, 1):
            flen = len(item[2])
            lim_b, lim_res = batch_budget_for_len("esm1b", flen, max_batch=max_batch)
            if batch_e:
                b_lim_b, b_lim_res = batch_budget_for_len("esm1b", len(batch_e[0][2]), max_batch=max_batch)
                if len(batch_e) >= min(lim_b, b_lim_b) or (batch_res + flen) > min(lim_res, b_lim_res):
                    flush_e(batch_e)
                    batch_e, batch_res = [], 0
            batch_e.append(item)
            batch_res += flen
            if pos == len(frags):
                flush_e(batch_e)
                batch_e, batch_res = [], 0
            if log_fn and (pos % 1000 == 0 or pos == len(frags)):
                dt = time.time() - t0
                log_fn(
                    f"  {log_prefix}{done_seqs:,}/{total_seqs:,} seqs ({done_res:,}/{total_res:,} res) "
                    f"in {dt:.1f}s | {done_res / max(dt, 1e-6):.0f} res/s"
                )
        assert not long_sum and len(results) == total_seqs
    else:
        batch: list[tuple[int, str]] = []
        batch_res = 0

        def flush(b: list[tuple[int, str]]) -> None:
            nonlocal n_batches, n_oom_split, n_oom_chunked, prof_backbone, prof_heads, prof_batches, done_seqs, done_res
            if not b:
                return
            if check_pause is not None:
                check_pause(f"{log_prefix}batch_{n_batches}")
            n_batches += 1
            do_prof = ((n_batches - 1) % profile_every == 0) and device.type == "cuda"
            seqs_b = [s for _, s in b]
            try:
                if do_prof:
                    torch.cuda.synchronize(device)
                    tb0 = time.perf_counter()
                embs = runner.forward_batch(seqs_b)
                if do_prof:
                    torch.cuda.synchronize(device)
                    prof_backbone += time.perf_counter() - tb0
                    tp0 = time.perf_counter()
                for (u_i, s), emb in zip(b, embs):
                    results[u_i] = heads_on_embedding(emb, global_model, head1, head2)
                    done_seqs += 1
                    done_res += len(s)
                if do_prof:
                    torch.cuda.synchronize(device)
                    prof_heads += time.perf_counter() - tp0
                    prof_batches += 1
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                n_oom_split += 1
                for u_i, seq_i in b:
                    if check_pause is not None:
                        check_pause(f"{log_prefix}oom_{u_i}")
                    try:
                        emb = runner.forward_batch([seq_i])[0]
                    except RuntimeError as e2:
                        if "out of memory" not in str(e2).lower():
                            raise
                        torch.cuda.empty_cache()
                        n_oom_chunked += 1
                        emb = runner.forward_single_chunked(seq_i, chunk_size=1536, overlap=256)
                    results[u_i] = heads_on_embedding(emb, global_model, head1, head2)
                    done_seqs += 1
                    done_res += len(seq_i)
            if check_pause is not None:
                check_pause(f"{log_prefix}after_batch_{n_batches}")

        for pos, (u_idx, seq) in enumerate(items_sorted_desc, 1):
            slen = len(seq)
            lim_b, lim_res = batch_budget_for_len(runner.backbone, slen, max_batch=max_batch)
            if batch:
                b_lim_b, b_lim_res = batch_budget_for_len(runner.backbone, len(batch[0][1]), max_batch=max_batch)
                if len(batch) >= min(lim_b, b_lim_b) or (batch_res + slen) > min(lim_res, b_lim_res) or lim_b == 1:
                    flush(batch)
                    batch, batch_res = [], 0
            batch.append((u_idx, seq))
            batch_res += slen
            if lim_b == 1 or pos == total_seqs:
                flush(batch)
                batch, batch_res = [], 0
            if log_fn and (pos % 1000 == 0 or pos == total_seqs):
                dt = time.time() - t0
                log_fn(
                    f"  {log_prefix}{done_seqs:,}/{total_seqs:,} seqs ({done_res:,}/{total_res:,} res) "
                    f"in {dt:.1f}s | {done_res / max(dt, 1e-6):.0f} res/s"
                )

    elapsed = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    stats = {
        "n_seqs": total_seqs,
        "n_res": total_res,
        "elapsed_s": elapsed,
        "seq_per_sec": total_seqs / max(elapsed, 1e-6),
        "res_per_sec": total_res / max(elapsed, 1e-6),
        "n_batches": n_batches,
        "n_oom_split": n_oom_split,
        "n_oom_chunked": n_oom_chunked,
        "peak_vram_gb": round(peak_gb, 3),
        "prof_batches": prof_batches,
        "prof_backbone_s": prof_backbone,
        "prof_heads_s": prof_heads,
    }
    return results, stats
