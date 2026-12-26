#!/usr/bin/env python3
"""Train Bifocal Global Branch (LinearCosineProjector) with Smooth-L1 TM-score regression."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bifocal.data import RandomUpperGroupedDataset, dense_upper_offsets, score_dev_pairs
from bifocal.io_utils import atomic_save_json, atomic_save_torch, load_pooled_pkl, read_fasta
from bifocal.models import LinearCosineProjector


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bifocal Global LinearCosineProjector.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p, gc = cfg["paths"], cfg["global_branch"]
    input_dim = int(cfg["input_dim"])
    output_dim = int(gc["output_dim"])
    beta = float(gc.get("smooth_l1_beta", 0.05))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "global_projector.pt"
    meta_path = args.output_dir / "global_train_meta.json"
    if ckpt_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("backbone") == cfg["backbone"] and int(meta.get("seed", -1)) == args.seed:
            print(f"[SKIP] Global checkpoint already exists: {ckpt_path}", flush=True)
            return
        raise RuntimeError(
            f"Existing global checkpoint in {args.output_dir} has "
            f"(backbone={meta.get('backbone')}, seed={meta.get('seed')}), "
            f"requested (backbone={cfg['backbone']}, seed={args.seed}); use a fresh --output-dir."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    scop_ids, _ = read_fasta(p["scope_train_fasta"])
    scop_embeddings = load_pooled_pkl(p["scope_train_pooled"], scop_ids)
    assert scop_embeddings.shape == (len(scop_ids), input_dim)
    scop_tm = np.array(np.load(p["scope_train_tm"]), dtype=np.float32)
    scop_offsets = dense_upper_offsets(len(scop_ids))
    scop_dev = np.array(np.load(p["scope_dev_ordinals"]))

    dataset = RandomUpperGroupedDataset(
        groups_per_epoch=int(gc.get("groups_per_epoch", 80000)),
        candidates_per_query=int(gc.get("candidates_per_query", 8)),
        seed=args.seed,
        split_seed=42,
        dense_tm_matrix=scop_tm,
        global_pair_offset=0,
        split_denominator=10,
        dev_ordinals=scop_dev,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(gc.get("batch_size", 64)),
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = LinearCosineProjector(
        input_dim=input_dim,
        output_dim=output_dim,
        dropout=float(gc.get("dropout", 0.0)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(gc["lr"]),
        weight_decay=float(gc["weight_decay"]),
    )
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_loss, best_epoch, no_improve = float("inf"), -1, 0
    history = []
    t_start = time.time()
    print(
        f"[Bifocal Global] Training {cfg['name']} Linear({input_dim}->{output_dim}) "
        f"Smooth-L1(beta={beta}) wd={gc['weight_decay']} seed={args.seed}",
        flush=True,
    )

    for epoch in range(int(gc["epochs"])):
        t0 = time.time()
        dataset.set_epoch(epoch)
        model.train()
        tot_loss, steps = 0.0, 0
        for sq, sc, sy in loader:
            q = scop_embeddings[sq].to(device, non_blocking=True)
            c = scop_embeddings[sc].to(device, non_blocking=True)
            y = sy.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                pred = model(q, c)
                loss = F.smooth_l1_loss(pred, y, beta=beta)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += float(loss.detach())
            steps += 1

        dev_pred, dev_tgt = score_dev_pairs(model, scop_embeddings, scop_dev, scop_offsets, scop_tm, device)
        val_l1 = float(F.smooth_l1_loss(torch.from_numpy(dev_pred), torch.from_numpy(dev_tgt), beta=beta).item())
        improved = val_l1 < best_loss
        if improved:
            best_loss, best_epoch, no_improve = val_l1, epoch, 0
            atomic_save_torch(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_config": model.cfg,
                    "epoch": epoch,
                    "best_val_smooth_l1": best_loss,
                    "seed": args.seed,
                    "backbone": cfg["backbone"],
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        rec = {
            "epoch": epoch,
            "train_loss": round(tot_loss / max(steps, 1), 6),
            "val_smooth_l1": round(val_l1, 6),
            "sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        if epoch % 5 == 0 or improved or epoch == int(gc["epochs"]) - 1:
            print(rec, flush=True)
        if epoch + 1 >= int(gc["min_epochs"]) and no_improve >= int(gc["early_stop_patience"]):
            print(f"[Bifocal Global] Early stop at ep={epoch} (best_ep={best_epoch}, loss={best_loss:.6f})", flush=True)
            break

    atomic_save_json(
        {
            "backbone": cfg["backbone"],
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_val_smooth_l1": round(best_loss, 6),
            "train_sec": round(time.time() - t_start, 1),
            "history": history,
        },
        meta_path,
    )
    print(f"[Bifocal Global] DONE -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
