#!/usr/bin/env python3
"""Train Bifocal Local Head 1 (H1): 3Di-guided CNN13 tokenizer (32 letters)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bifocal.data import pack_proteins_3di, read_domain_ids
from bifocal.io_utils import atomic_save_json, atomic_save_torch
from bifocal.models import GuidedTokenizer


@torch.inference_mode()
def evaluate_packs(
    model: GuidedTokenizer,
    packs: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    temperature: float,
) -> dict:
    model.eval()
    k = model.num_tokens
    total = correct = 0
    nll_sum = 0.0
    counts = torch.zeros(k, dtype=torch.int64)
    use_amp = device.type == "cuda"
    for x_cpu, y_cpu in packs:
        x = x_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            out = model(x, temperature=temperature)
        keep = y != -100
        p_3di = out["p_3di"][keep].float().clamp_min(1e-8)
        yk = y[keep]
        code = out["hard_code"][keep].detach().cpu()
        nll_sum += float(F.nll_loss(p_3di.log(), yk, reduction="sum").item())
        correct += int((p_3di.argmax(-1) == yk).sum().item())
        counts += torch.bincount(code, minlength=k)
        total += int(yk.numel())
    probs = counts.double() / max(counts.sum().item(), 1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum().item()
    return {
        "guide_nll": nll_sum / max(total, 1),
        "predicted_3di_accuracy": correct / max(total, 1),
        "active_tokens": int((counts > 0).sum().item()),
        "token_perplexity": float(math.exp(ent)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bifocal Local Head 1 (H1, 3Di-guided CNN13).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p, h1 = cfg["paths"], cfg["head1"]
    input_dim = int(cfg["input_dim"])
    k1 = int(h1["num_tokens"])
    beta1 = float(h1["balance_weight"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "head1_tokenizer.pt"
    meta_path = args.output_dir / "head1_train_meta.json"
    if ckpt_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("backbone") == cfg["backbone"] and int(meta.get("seed", -1)) == args.seed:
            print(f"[SKIP] Head 1 checkpoint already exists: {ckpt_path}", flush=True)
            return
        raise RuntimeError(
            f"Existing Head 1 checkpoint in {args.output_dir} has "
            f"(backbone={meta.get('backbone')}, seed={meta.get('seed')}), "
            f"requested (backbone={cfg['backbone']}, seed={args.seed}); use a fresh --output-dir."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    try:
        tok_payload = torch.load(p["scope_3di_tokens"], map_location="cpu", weights_only=False)
    except TypeError:
        tok_payload = torch.load(p["scope_3di_tokens"], map_location="cpu")
    labels, masks = tok_payload["tokens"], tok_payload["valid_masks"]

    train_ids = read_domain_ids(p["train_domains_tsv"])
    dev_ids = read_domain_ids(p["dev_domains_tsv"])
    train_packs = pack_proteins_3di(train_ids, p["scope_train_residue_dir"], labels, masks, input_dim)
    dev_packs = pack_proteins_3di(dev_ids, p["scope_train_residue_dir"], labels, masks, input_dim)
    print(
        f"[Bifocal H1] Packed {len(train_ids)} train ({len(train_packs)} packs) / "
        f"{len(dev_ids)} dev ({len(dev_packs)} packs)",
        flush=True,
    )

    model = GuidedTokenizer(
        input_dim=input_dim,
        num_tokens=k1,
        dropout=float(h1.get("dropout", 0.0)),
        architecture=str(h1.get("architecture", "cnn13")),
        cnn_channels=int(h1["cnn_channels"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(h1["lr"]),
        weight_decay=float(h1["weight_decay"]),
    )
    min_lr = float(h1.get("min_lr", 2.0e-5))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(h1.get("lr_reduce_factor", 0.2)),
        patience=int(h1.get("lr_reduce_patience", 6)),
        min_lr=min_lr,
    )
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    t_start_val = float(h1.get("temp_start", 1.0))
    t_end_val = float(h1.get("temp_end", 0.25))
    t_anneal = int(h1.get("temp_anneal_epochs", 40))
    epochs = int(h1["epochs"])
    min_epochs = int(h1["min_epochs"])
    patience = int(h1["patience"])

    best_nll, best_ep, stale = float("inf"), -1, 0
    history = []
    t0_all = time.time()

    for epoch in range(epochs):
        progress = min(1.0, epoch / max(t_anneal, 1))
        temp = t_start_val * ((t_end_val / t_start_val) ** progress)
        model.train()
        order = list(range(len(train_packs)))
        random.shuffle(order)
        tr_loss = 0.0
        for idx in order:
            x_cpu, y_cpu = train_packs[idx]
            x = x_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                out = model(x, temperature=temp)
            keep = y != -100
            p_3di = out["p_3di"][keep].float().clamp_min(1e-8)
            soft = out["soft"][keep].float().clamp_min(1e-8)
            loss_guide = F.nll_loss(p_3di.log(), y[keep])
            usage = soft.mean(dim=0)
            loss_bal = (usage * (usage.clamp_min(1e-8).log() + math.log(k1))).sum()
            loss = float(h1["guide_weight"]) * loss_guide + beta1 * loss_bal
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.detach())

        val = evaluate_packs(model, dev_packs, device, temperature=t_end_val)
        scheduler.step(val["guide_nll"])
        improved = val["guide_nll"] < best_nll - 1e-4
        if improved:
            best_nll, best_ep, stale = val["guide_nll"], epoch, 0
            atomic_save_torch(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_config": model.config(),
                    "epoch": epoch,
                    "best_val_guide_nll": best_nll,
                    "val_metrics": val,
                    "seed": args.seed,
                    "backbone": cfg["backbone"],
                },
                ckpt_path,
            )
        else:
            stale += 1

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "temp": round(temp, 4),
            "train_loss": round(tr_loss / max(len(train_packs), 1), 5),
            "val_nll": round(val["guide_nll"], 5),
            "val_3di_acc": round(val["predicted_3di_accuracy"], 4),
            "active": val["active_tokens"],
            "perp": round(val["token_perplexity"], 2),
        }
        history.append(rec)
        if epoch % 5 == 0 or improved or epoch == epochs - 1:
            print(rec, flush=True)
        at_min_lr = float(optimizer.param_groups[0]["lr"]) <= min_lr + 1e-12
        if epoch + 1 >= min_epochs and at_min_lr and stale >= patience:
            print(f"[Bifocal H1] Converged at ep={epoch} (best_ep={best_ep}, nll={best_nll:.5f})", flush=True)
            break

    atomic_save_json(
        {
            "backbone": cfg["backbone"],
            "seed": args.seed,
            "best_epoch": best_ep,
            "best_val_guide_nll": round(best_nll, 5),
            "train_sec": round(time.time() - t0_all, 1),
            "history": history,
        },
        meta_path,
    )
    print(f"[Bifocal H1] DONE -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
