#!/usr/bin/env python3
"""Train Bifocal Local Head 2 (H2, correspondence) and calibrate substitution/gap parameters.

Protocol:
  - Architecture: two-layer 1D-CNN (13-residue receptive field, 128 hidden channels, 32 letters).
  - Objective: bidirectional InfoNCE over aligned residue pairs with in-batch and local-neighbor
    (radius=6) negatives, plus H1-H2 mutual information penalty and codebook balance regularization.
  - Calibration: fit temporary (M1, M2) on the train fold split, select (w2, gap_open, gap_extend)
    for Dual and gap_open for Dual+AA on held-out dev folds, then refit final (M1, M2) on all
    training domains.
"""
from __future__ import annotations

import argparse
import csv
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

from bifocal.blosum62 import blosum62_matrix, sequence_to_aa_indices
from bifocal.data import AnchorStore, read_domain_ids, scan_correspondence_records
from bifocal.io_utils import atomic_save_json, atomic_save_torch, file_sha256, read_fasta
from bifocal.log_odds import fit_log_odds, save_matrix
from bifocal.models import CorrespondenceTokenizer, load_head1_checkpoint, load_head2_checkpoint
from bifocal.sw_engine import LocalAlignmentSW, pack_tokens


def binary_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware binary average precision matching scikit-learn's average_precision_score."""
    y = np.asarray(y_true, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order].astype(np.float64)
    tp = np.cumsum(y_sorted)
    distinct_end = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tp_thr = tp[distinct_end]
    prec = tp_thr / (distinct_end + 1.0)
    rec = tp_thr / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def pack_batch(protein_ids: list[str], embs: dict, z1s: dict, input_dim: int, sep: int = 6):
    parts_x, parts_z1, offsets, lengths, cur = [], [], {}, {}, 0
    zero_x = torch.zeros((sep, input_dim), dtype=torch.float16)
    zero_z1 = torch.zeros(sep, dtype=torch.uint8)
    for i, pid in enumerate(protein_ids):
        if i:
            parts_x.append(zero_x)
            parts_z1.append(zero_z1)
            cur += sep
        offsets[pid] = cur
        length = embs[pid].shape[0]
        lengths[pid] = length
        parts_x.append(embs[pid])
        parts_z1.append(z1s[pid])
        cur += length
    return torch.cat(parts_x, dim=0), torch.cat(parts_z1, dim=0), offsets, lengths


def build_radius_shifts(pos_arr: np.ndarray, seq_len: int, base_off: int, radius: int):
    shifts = np.array([d for d in range(-radius, radius + 1) if d != 0], dtype=np.int64)
    cand = pos_arr.astype(np.int64)[:, None] + shifts[None, :]
    valid = (cand >= 0) & (cand < seq_len)
    safe = np.where(valid, cand, 0) + base_off
    return safe, valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bifocal Head 2 (H2) and calibrate SW parameters.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--head1-ckpt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p, h2_cfg, cal_cfg = cfg["paths"], cfg["head2"], cfg["calibration"]
    input_dim = int(cfg["input_dim"])
    k1 = int(cfg["head1"]["num_tokens"])
    k2 = int(h2_cfg["num_tokens"])
    radius = int(h2_cfg["local_radius"])
    mi_w = float(h2_cfg["mi_weight"])
    bal_w = float(h2_cfg["balance_weight"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    h1_ckpt = args.head1_ckpt if args.head1_ckpt is not None else (args.output_dir / "head1_tokenizer.pt")
    h1_sha256 = file_sha256(h1_ckpt)
    h2_ckpt = args.output_dir / "head2_tokenizer.pt"
    cal_path = args.output_dir / "calibration.json"
    m1_path = args.output_dir / "m1_log_odds.npz"
    m2_path = args.output_dir / "m2_log_odds.npz"
    if h2_ckpt.is_file():
        _, h2_meta = load_head2_checkpoint(h2_ckpt, torch.device("cpu"))
        if (
            h2_meta.get("backbone") not in (None, cfg["backbone"])
            or (h2_meta.get("seed") is not None and int(h2_meta["seed"]) != args.seed)
            or (h2_meta.get("head1_sha256") is not None and h2_meta["head1_sha256"] != h1_sha256)
        ):
            raise RuntimeError(
                f"Existing Head 2 checkpoint in {args.output_dir} does not match "
                f"(backbone={cfg['backbone']}, seed={args.seed}, head1_ckpt={h1_ckpt}); use a fresh --output-dir."
            )
    if h2_ckpt.is_file() and cal_path.is_file() and m1_path.is_file() and m2_path.is_file():
        print(f"[SKIP] Head 2 & calibration already complete in {args.output_dir}", flush=True)
        return

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda"
    head1, _ = load_head1_checkpoint(h1_ckpt, device)

    train_ids = read_domain_ids(p["train_domains_tsv"])
    dev_ids = read_domain_ids(p["dev_domains_tsv"])
    all_td_ids = train_ids + dev_ids
    emb_dir = Path(p["scope_train_residue_dir"])

    embs_td, z1_td_t, z1_td_np = {}, {}, {}
    with torch.inference_mode():
        for d in all_td_ids:
            try:
                x = torch.load(emb_dir / f"{d}.pt", map_location="cpu", weights_only=False).float()
            except TypeError:
                x = torch.load(emb_dir / f"{d}.pt", map_location="cpu").float()
            embs_td[d] = x.half()
            zt = head1.encode_hard(x.to(device)).cpu()
            z1_td_t[d] = zt
            z1_td_np[d] = zt.numpy().astype(np.uint8)

    _, seq_map = read_fasta(p["scope_train_fasta"])
    aa = {k: sequence_to_aa_indices(s) for k, s in seq_map.items()}
    store = AnchorStore()
    tr_set, dv_set = set(train_ids), set(dev_ids)
    train_pairs, dev_pairs = [], []
    for rec in scan_correspondence_records(p["gtalign_corr_dir"], min_anchors=20):
        if rec.query_id in tr_set and rec.reference_id in tr_set:
            dest = train_pairs
        elif rec.query_id in dv_set and rec.reference_id in dv_set:
            dest = dev_pairs
        else:
            continue
        left, right = store.get_within_5a(rec)
        keep = (aa[rec.query_id][left] < 20) & (aa[rec.reference_id][right] < 20)
        l_idx, r_idx = left[keep].astype(np.int32), right[keep].astype(np.int32)
        if len(l_idx) >= 16:
            dest.append((rec.query_id, rec.reference_id, l_idx, r_idx))
    all_td_pairs = train_pairs + dev_pairs
    print(
        f"[Bifocal H2] Loaded {len(all_td_ids)} domains | train_pairs={len(train_pairs)}, dev_pairs={len(dev_pairs)}",
        flush=True,
    )

    m1_tr, _, _ = fit_log_odds(z1_td_np, train_pairs, k1)
    _, c1_td, s1_td_meta = fit_log_odds(z1_td_np, all_td_pairs, k1)
    save_matrix(args.output_dir / "m1_log_odds.npz", c1_td, s1_td_meta)

    if h2_ckpt.is_file():
        model, _ = load_head2_checkpoint(h2_ckpt, device)
    else:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        rng = np.random.default_rng(args.seed)

        model = CorrespondenceTokenizer(
            input_dim=input_dim,
            cnn_channels=int(h2_cfg["cnn_channels"]),
            num_tokens=k2,
            dropout=float(h2_cfg.get("dropout", 0.0)),
        ).to(device)
        lr_max = float(h2_cfg["lr"])
        lr_min = float(h2_cfg.get("min_lr", 1e-5))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=float(h2_cfg["weight_decay"]))
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        total_epochs = int(h2_cfg["epochs"])
        warmup = int(h2_cfg.get("warmup_epochs", 2))
        t_start = float(h2_cfg.get("temp_start", 1.0))
        t_end = float(h2_cfg.get("temp_end", 0.50))
        t_anneal = int(h2_cfg.get("temp_anneal_epochs", 10))
        pairs_per_ep = int(h2_cfg["pairs_per_epoch"])
        batch_pairs = int(h2_cfg["batch_pairs"])
        anchors_per_pair = int(h2_cfg["anchors_per_pair"])
        nce_temp = float(h2_cfg["nce_temp"])
        t0 = time.time()

        for epoch in range(total_epochs):
            if epoch < warmup:
                lr = lr_max * (epoch + 1) / max(warmup, 1)
            else:
                prog = (epoch - warmup) / max(total_epochs - warmup - 1, 1)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = lr
            temp = max(t_end, t_start * ((t_end / t_start) ** (epoch / max(t_anneal, 1))))

            model.train()
            order = rng.choice(len(train_pairs), size=min(pairs_per_ep, len(train_pairs)), replace=False)
            ep_nce = ep_mi = ep_bal = 0.0
            steps = 0
            for s in range(0, len(order), batch_pairs):
                batch = [train_pairs[i] for i in order[s : s + batch_pairs]]
                pids = list(dict.fromkeys([x for q, r, _, _ in batch for x in (q, r)]))
                x_pack, z1_pack, offs, lens = pack_batch(pids, embs_td, z1_td_t, input_dim)

                idx_a, idx_b, idx_an_l, mask_an_l, idx_bn_l, mask_bn_l = [], [], [], [], [], []
                for q, r, l_idx, r_idx in batch:
                    take = rng.choice(len(l_idx), size=min(anchors_per_pair, len(l_idx)), replace=False)
                    la, rb = l_idx[take], r_idx[take]
                    idx_a.append(offs[q] + la)
                    idx_b.append(offs[r] + rb)
                    an_i, an_m = build_radius_shifts(la, lens[q], offs[q], radius)
                    bn_i, bn_m = build_radius_shifts(rb, lens[r], offs[r], radius)
                    idx_an_l.append(an_i)
                    mask_an_l.append(an_m)
                    idx_bn_l.append(bn_i)
                    mask_bn_l.append(bn_m)

                ia = torch.from_numpy(np.concatenate(idx_a)).long().to(device)
                ib = torch.from_numpy(np.concatenate(idx_b)).long().to(device)
                ian = torch.from_numpy(np.concatenate(idx_an_l, axis=0)).long().to(device)
                man = torch.from_numpy(np.concatenate(mask_an_l, axis=0)).bool().to(device)
                ibn = torch.from_numpy(np.concatenate(idx_bn_l, axis=0)).long().to(device)
                mbn = torch.from_numpy(np.concatenate(mask_bn_l, axis=0)).bool().to(device)
                x_dev = x_pack.to(device)
                z1_dev = z1_pack.to(device).long()

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                    logits = model.encode_logits(x_dev.float())
                probs_soft = F.softmax(logits.float() / temp, dim=-1)
                rep = F.normalize(probs_soft, dim=-1)
                pa, pb = rep[ia], rep[ib]
                sim = (pa @ pb.T) / nce_temp
                targets = torch.arange(sim.shape[0], device=device)

                sim_loc_ab = ((pa.unsqueeze(1) * rep[ibn]).sum(dim=-1) / nce_temp).masked_fill(~mbn, -1e9)
                sim_loc_ba = ((pb.unsqueeze(1) * rep[ian]).sum(dim=-1) / nce_temp).masked_fill(~man, -1e9)
                loss_nce = 0.5 * (
                    F.cross_entropy(torch.cat([sim, sim_loc_ab], dim=1), targets)
                    + F.cross_entropy(torch.cat([sim.T, sim_loc_ba], dim=1), targets)
                )
                p_all = torch.cat([probs_soft[ia], probs_soft[ib]], dim=0)
                z1_oh = F.one_hot(torch.cat([z1_dev[ia], z1_dev[ib]], dim=0), k1).float()
                joint = ((z1_oh.T @ p_all) / p_all.shape[0]).clamp_min(1e-7)
                p1, p2 = joint.sum(dim=1, keepdim=True), joint.sum(dim=0, keepdim=True)
                loss_mi = (joint * (joint.log() - p1.log() - p2.log())).sum()
                usage = p_all.mean(dim=0).clamp_min(1e-7)
                loss_bal = (usage * (usage.log() + math.log(k2))).sum()

                loss = loss_nce + mi_w * loss_mi + bal_w * loss_bal
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                ep_nce += float(loss_nce.item())
                ep_mi += float(loss_mi.item())
                ep_bal += float(loss_bal.item())
                steps += 1
            if epoch in (0, 4, 9, total_epochs - 1):
                print(
                    f"  [H2] ep={epoch:2d} lr={lr:.1e} tau={temp:.3f} "
                    f"nce={ep_nce / steps:.3f} mi={ep_mi / steps:.3f} bal={ep_bal / steps:.4f}",
                    flush=True,
                )

        model.eval()
        atomic_save_torch(
            {
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_config": model.config(),
                "epoch": total_epochs - 1,
                "seed": args.seed,
                "backbone": cfg["backbone"],
                "head1_sha256": h1_sha256,
            },
            h2_ckpt,
        )
        print(f"[Bifocal H2] Trained in {time.time() - t0:.1f}s -> {h2_ckpt}", flush=True)

    t2_td = {}
    with torch.inference_mode():
        for d in all_td_ids:
            try:
                x = torch.load(emb_dir / f"{d}.pt", map_location="cpu", weights_only=False).float()
            except TypeError:
                x = torch.load(emb_dir / f"{d}.pt", map_location="cpu").float()
            t2_td[d] = model.encode_hard(x.to(device)).cpu().numpy().astype(np.uint8)
    m2_tr, _, _ = fit_log_odds(t2_td, train_pairs, k2)
    _, c2_td, s2_td_meta = fit_log_odds(t2_td, all_td_pairs, k2)
    save_matrix(args.output_dir / "m2_log_odds.npz", c2_td, s2_td_meta)

    with open(p["dev_domains_tsv"], encoding="utf-8") as f:
        drows = list(csv.DictReader(f, delimiter="\t"))
    dids = [r["domain_id"] for r in drows]
    folds = np.asarray([r["fold"] for r in drows])
    same_fold = folds[:, None] == folds[None, :]
    np.fill_diagonal(same_fold, False)

    s1_dev = [np.ascontiguousarray(z1_td_np[d], dtype=np.uint8) for d in dids]
    s2_dev = [np.ascontiguousarray(t2_td[d], dtype=np.uint8) for d in dids]
    aa_dev = [np.ascontiguousarray(aa[d], dtype=np.uint8) for d in dids]
    dev_ord = sorted(range(len(dids)), key=lambda i: (-len(s1_dev[i]), i))
    sf_s = same_fold[np.ix_(dev_ord, dev_ord)]
    elig = np.flatnonzero(sf_s.any(1))
    dev_q1, dev_qo = pack_tokens([s1_dev[i] for i in dev_ord])
    dev_q2, _ = pack_tokens([s2_dev[i] for i in dev_ord])
    dev_aa, _ = pack_tokens([aa_dev[i] for i in dev_ord])

    sw = LocalAlignmentSW(threads=args.threads)
    sc_buf = np.empty((len(dids), len(dids)), dtype=np.float32)

    grid = []
    for w2 in cal_cfg["w2_grid"]:
        m2s = np.ascontiguousarray(m2_tr * float(w2), dtype=np.float32)
        for go in cal_cfg["gap_open_grid"]:
            for ge in cal_cfg["gap_extend_grid"]:
                sc = sw.score_packed_2ch(
                    dev_q1, dev_q2, dev_qo, dev_q1, dev_q2, dev_qo,
                    m1_tr, m2s, float(go), float(ge), chunk_q=len(dids), out=sc_buf,
                )
                np.fill_diagonal(sc, -1e9)
                ap = float(np.mean([binary_average_precision(sf_s[i], sc[i]) for i in elig]))
                grid.append({"w2": float(w2), "gap_open": float(go), "gap_extend": float(ge), "dev_map": ap})
    best_dual = dict(max(grid, key=lambda r: r["dev_map"]))
    best_dual["dev_map"] = round(best_dual["dev_map"], 5)

    # Select Dual+AA gap_open holding w2 fixed from the Dual grid (unit BLOSUM62 weight, gap_extend=1.0).
    m2s_best = np.ascontiguousarray(m2_tr * float(best_dual["w2"]), dtype=np.float32)
    m_aa = blosum62_matrix(1.0)
    aa_grid = []
    for go in cal_cfg.get("aa_gap_open_grid", [6.0, 8.0, 10.0, 12.0]):
        sc = sw.score_packed_3ch(
            dev_q1, dev_q2, dev_aa, dev_qo, dev_q1, dev_q2, dev_aa, dev_qo,
            m1_tr, m2s_best, m_aa, float(go), 1.0, chunk_q=len(dids), out=sc_buf,
        )
        np.fill_diagonal(sc, -1e9)
        ap = float(np.mean([binary_average_precision(sf_s[i], sc[i]) for i in elig]))
        aa_grid.append({
            "w2": float(best_dual["w2"]),
            "gap_open": float(go),
            "gap_extend": 1.0,
            "aa_weight": 1.0,
            "dev_map": ap,
        })
    best_dual_aa = dict(max(aa_grid, key=lambda r: r["dev_map"]))
    best_dual_aa["dev_map"] = round(best_dual_aa["dev_map"], 5)

    atomic_save_json(
        {
            "dual": best_dual,
            "dual_aa": best_dual_aa,
            "grid": {
                "w2": [float(v) for v in cal_cfg["w2_grid"]],
                "gap_open": [float(v) for v in cal_cfg["gap_open_grid"]],
                "gap_extend": [float(v) for v in cal_cfg["gap_extend_grid"]],
            },
        },
        cal_path,
    )
    print(f"[Bifocal Calibration] Dual={best_dual} | Dual+AA={best_dual_aa} -> {cal_path}", flush=True)


if __name__ == "__main__":
    main()
