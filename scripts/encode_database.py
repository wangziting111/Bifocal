#!/usr/bin/env python3
"""Single-pass streaming, resumable FASTA encoder for Bifocal.

Runs one frozen PLM forward pass per unique sequence (without storing dense L x D embeddings)
and writes a compact Bifocal index directory:
  - acc_manifest.npz
  - bifocal_index_all/{global_fp16.npy, local_10bit.bin, aa_u8.bin, offsets_u64.npy}
  - encoding_metrics.json

Supports graceful pause/resume via SIGTERM/SIGINT or --pause-file (exits with code 42 after
the current micro-batch).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bifocal.backbones import BACKBONE_DIMS, BackboneRunner, backbone_dtype_desc, encode_item_list
from bifocal.blosum62 import sequence_to_aa_indices
from bifocal.io_utils import (
    atomic_save_json,
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_bytes,
    checkpoint_fingerprint,
    clean_aa,
    fasta_fingerprint,
    pack_10bit_tokens,
    read_fasta,
    unpack_10bit_tokens,
)
from bifocal.models import load_global_checkpoint, load_head1_checkpoint, load_head2_checkpoint

MAX_INDEX_TARGETS = 1 << 20  # 20-bit sequence ID limit in libbifocal_prefilter
EXIT_PAUSED = 42
_PAUSE_SIGNALLED = False
_PAUSE_SIGNAME = ""


class PauseRequested(Exception):
    pass


def _on_signal(signum: int, _frame) -> None:
    global _PAUSE_SIGNALLED, _PAUSE_SIGNAME
    _PAUSE_SIGNALLED = True
    try:
        _PAUSE_SIGNAME = signal.Signals(signum).name
    except Exception:
        _PAUSE_SIGNAME = str(signum)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def resolve_ckpt_paths(ckpt_dir: Path) -> tuple[Path, Path, Path]:
    paths = (
        ckpt_dir / "global_projector.pt",
        ckpt_dir / "head1_tokenizer.pt",
        ckpt_dir / "head2_tokenizer.pt",
    )
    for label, p in zip(("global", "head1", "head2"), paths):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label} checkpoint: {p}")
    return paths


def shard_done(shards_dir: Path, idx: int) -> bool:
    return (
        (shards_dir / f"shard_{idx:04d}.done").is_file()
        and (shards_dir / f"shard_{idx:04d}.npz").is_file()
        and (shards_dir / f"shard_{idx:04d}_stats.json").is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode a protein FASTA database into a Bifocal index.")
    parser.add_argument("--config", type=Path, required=True, help="Backbone YAML config (configs/*.yaml)")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Trained Bifocal checkpoint directory")
    parser.add_argument("--fasta", type=Path, required=True, help="Input protein FASTA file")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output Bifocal index directory")
    parser.add_argument("--model-path", type=Path, default=None, help="Optional override for frozen PLM path")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--pause-file", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    backbone = str(cfg["backbone"])
    dim = BACKBONE_DIMS[backbone]
    model_path = args.model_path if args.model_path is not None else Path(cfg["paths"]["backbone_model"])
    g_ckpt, h1_ckpt, h2_ckpt = resolve_ckpt_paths(args.ckpt_dir)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def check_pause(where: str = "") -> None:
        if _PAUSE_SIGNALLED:
            raise PauseRequested(f"signal {_PAUSE_SIGNAME} at {where}")
        if args.pause_file is not None and args.pause_file.exists():
            raise PauseRequested(f"pause file {args.pause_file} at {where}")

    torch.set_num_threads(4)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = args.out_dir
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    prod_dir = out_dir / "bifocal_index_all"
    ckpt_fp = checkpoint_fingerprint(args.ckpt_dir)

    try:
        check_pause("startup")
        t_start = time.time()
        acc_ids, smap = read_fasta(args.fasta)
        n_all = len(acc_ids)
        if n_all > MAX_INDEX_TARGETS:
            raise ValueError(
                f"Input FASTA has {n_all:,} sequences, exceeding the Bifocal seed-index limit of "
                f"{MAX_INDEX_TARGETS:,} targets."
            )
        clean_all = [clean_aa(smap[a]) for a in acc_ids]
        for acc, seq in zip(acc_ids, clean_all):
            if not seq:
                raise ValueError(f"Sequence {acc!r} has zero residues after sanitization")
        fasta_fp = fasta_fingerprint(acc_ids, clean_all)

        meta_path = out_dir / "index_meta.json"
        required_final = (
            out_dir / "encoding_metrics.json",
            meta_path,
            out_dir / "acc_manifest.npz",
            prod_dir / "global_fp16.npy",
            prod_dir / "local_10bit.bin",
            prod_dir / "aa_u8.bin",
            prod_dir / "offsets_u64.npy",
        )
        resolved_model = str(model_path.resolve())
        if all(p.is_file() for p in required_final):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("backbone") == backbone
                and meta.get("model_path") == resolved_model
                and meta.get("fasta_sha256") == fasta_fp
                and meta.get("ckpt_fingerprint") == ckpt_fp
            ):
                log(f"[SKIP] Index already complete and verified -> {out_dir}")
                return
            raise ValueError(
                f"Completed index in {out_dir} was built with different FASTA, backbone, model, or checkpoint; "
                "use a fresh --out-dir."
            )

        acc_lens = np.array([len(s) for s in clean_all], dtype=np.int32)
        total_res_all = int(acc_lens.sum())

        unique_seqs = sorted(set(clean_all), key=lambda s: (len(s), s), reverse=True)
        seq2u = {s: i for i, s in enumerate(unique_seqs)}
        acc_to_uniq = np.array([seq2u[s] for s in clean_all], dtype=np.int32)
        uniq_lens = np.array([len(s) for s in unique_seqs], dtype=np.int32)
        n_uniq = len(unique_seqs)
        total_res_uniq = int(uniq_lens.sum())
        del clean_all, seq2u, smap
        gc.collect()

        plan_path = out_dir / "shard_plan.json"
        expected_plan = {
            "backbone": backbone,
            "model_path": resolved_model,
            "fasta_sha256": fasta_fp,
            "ckpt_fingerprint": ckpt_fp,
            "n_all": n_all,
            "n_uniq": n_uniq,
            "shard_size": args.shard_size,
        }
        if plan_path.is_file():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            mismatches = [k for k, v in expected_plan.items() if plan.get(k) != v]
            if mismatches:
                raise ValueError(
                    f"Cannot resume encoding in {out_dir}: mismatched {mismatches} against existing shard_plan.json"
                )
        else:
            atomic_save_json(expected_plan, plan_path)

        manifest_path = out_dir / "acc_manifest.npz"
        if not manifest_path.is_file():
            atomic_save_npz(
                manifest_path,
                acc_ids=np.array(acc_ids),
                acc_to_uniq=acc_to_uniq,
                acc_lens=acc_lens,
                uniq_lens=uniq_lens,
            )

        n_shards = (n_uniq + args.shard_size - 1) // args.shard_size
        todo = [s for s in range(n_shards) if not shard_done(shards_dir, s)]
        log(
            f"[Bifocal Encode {backbone}] {n_all:,} acc -> {n_uniq:,} uniq ({total_res_uniq:,} res) | "
            f"{n_shards - len(todo)}/{n_shards} shards done"
        )

        model_load_s = 0.0
        if todo:
            check_pause("before_load")
            global_model, _ = load_global_checkpoint(g_ckpt, device)
            head1, _ = load_head1_checkpoint(h1_ckpt, device)
            head2, _ = load_head2_checkpoint(h2_ckpt, device)
            g_dim = int(global_model.output_dim)
            runner = BackboneRunner(backbone, model_path, device)
            model_load_s = runner.load_s
            try:
                check_pause("after_load")
                for s_idx in todo:
                    check_pause(f"before_shard_{s_idx:04d}")
                    lo = s_idx * args.shard_size
                    hi = min(lo + args.shard_size, n_uniq)
                    items = [(u_i, unique_seqs[u_i]) for u_i in range(lo, hi)]
                    res_map, st = encode_item_list(
                        items, runner, global_model, head1, head2, device=device,
                        max_batch=args.max_batch, check_pause=check_pause,
                        log_fn=log, log_prefix=f"[{backbone}:S{s_idx:04d}] ",
                    )
                    m = hi - lo
                    pooled_sh = np.empty((m, dim), dtype=np.float32)
                    global_sh = np.empty((m, g_dim), dtype=np.float16)
                    offs_sh = np.zeros(m + 1, dtype=np.int64)
                    z1_p, z2_p = [], []
                    for k, u_i in enumerate(range(lo, hi)):
                        p, g, z1, z2 = res_map[u_i]
                        pooled_sh[k] = p
                        global_sh[k] = g
                        z1_p.append(z1)
                        z2_p.append(z2)
                        offs_sh[k + 1] = offs_sh[k] + len(z1)
                    atomic_save_npz(
                        shards_dir / f"shard_{s_idx:04d}.npz",
                        lo=np.int64(lo), hi=np.int64(hi),
                        pooled_f32=pooled_sh, global_fp16=global_sh,
                        z1=np.concatenate(z1_p), z2=np.concatenate(z2_p), offsets=offs_sh,
                    )
                    atomic_save_json(st, shards_dir / f"shard_{s_idx:04d}_stats.json")
                    done_tmp = shards_dir / f"shard_{s_idx:04d}.done.{os.getpid()}.tmp"
                    done_tmp.write_text("ok\n", encoding="utf-8")
                    done_tmp.replace(shards_dir / f"shard_{s_idx:04d}.done")
                    log(
                        f"=== [{backbone}] Saved shard {s_idx:04d}/{n_shards - 1:04d} "
                        f"({st['res_per_sec']:.0f} res/s, peak={st['peak_vram_gb']:.2f} GB) ==="
                    )
            finally:
                del runner, global_model, head1, head2
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

        check_pause("before_consolidate")
        log(f"[{backbone}] Consolidating {n_shards} shards...")
        with np.load(shards_dir / "shard_0000.npz") as sh0:
            g_dim = int(sh0["global_fp16"].shape[1])

        global_uniq = np.empty((n_uniq, g_dim), dtype=np.float16)
        z1_uniq = np.empty(total_res_uniq, dtype=np.uint8)
        z2_uniq = np.empty(total_res_uniq, dtype=np.uint8)
        offs_uniq = np.zeros(n_uniq + 1, dtype=np.int64)
        enc_wall = peak_gb = 0.0
        cur_res = 0
        for s_idx in range(n_shards):
            with np.load(shards_dir / f"shard_{s_idx:04d}.npz") as sh:
                lo, hi = int(sh["lo"]), int(sh["hi"])
                global_uniq[lo:hi] = sh["global_fp16"]
                z1_sh, z2_sh, off_sh = sh["z1"], sh["z2"], sh["offsets"]
                n_r = len(z1_sh)
                z1_uniq[cur_res : cur_res + n_r] = z1_sh
                z2_uniq[cur_res : cur_res + n_r] = z2_sh
                offs_uniq[lo + 1 : hi + 1] = cur_res + off_sh[1:]
                cur_res += n_r
            st = json.loads((shards_dir / f"shard_{s_idx:04d}_stats.json").read_text(encoding="utf-8"))
            enc_wall += float(st["elapsed_s"])
            peak_gb = max(peak_gb, float(st["peak_vram_gb"]))

        assert cur_res == total_res_uniq and np.array_equal(np.diff(offs_uniq), uniq_lens)

        prod_dir.mkdir(parents=True, exist_ok=True)
        atomic_save_npy(prod_dir / "global_fp16.npy", global_uniq[acc_to_uniq])
        offs_all = np.zeros(n_all + 1, dtype=np.uint64)
        offs_all[1:] = np.cumsum(acc_lens, dtype=np.uint64)
        atomic_save_npy(prod_dir / "offsets_u64.npy", offs_all)

        z1_all = np.empty(total_res_all, dtype=np.uint8)
        z2_all = np.empty(total_res_all, dtype=np.uint8)
        aa_all = np.empty(total_res_all, dtype=np.uint8)
        aa_uniq_list = [sequence_to_aa_indices(s) for s in unique_seqs]
        cur = 0
        for u_idx in acc_to_uniq:
            s0, s1 = int(offs_uniq[u_idx]), int(offs_uniq[u_idx + 1])
            length = s1 - s0
            z1_all[cur : cur + length] = z1_uniq[s0:s1]
            z2_all[cur : cur + length] = z2_uniq[s0:s1]
            aa_all[cur : cur + length] = aa_uniq_list[int(u_idx)]
            cur += length
        assert cur == total_res_all

        packed_all = pack_10bit_tokens(z1_all, z2_all)
        n_chk = min(4096, (len(z1_all) // 4) * 4)
        if n_chk > 0:
            u1, u2 = unpack_10bit_tokens(packed_all[: (n_chk // 4) * 5], n_chk)
            assert np.array_equal(u1, z1_all[:n_chk]) and np.array_equal(u2, z2_all[:n_chk])
        atomic_write_bytes(prod_dir / "local_10bit.bin", packed_all)
        atomic_write_bytes(prod_dir / "aa_u8.bin", aa_all.tobytes())

        idx_bytes = (
            (prod_dir / "global_fp16.npy").stat().st_size
            + (prod_dir / "local_10bit.bin").stat().st_size
            + (prod_dir / "aa_u8.bin").stat().st_size
            + (prod_dir / "offsets_u64.npy").stat().st_size
        )
        atomic_save_json(
            {
                "framework": "Bifocal",
                "backbone": backbone,
                "model_path": resolved_model,
                "ckpt_fingerprint": ckpt_fp,
                "fasta_sha256": fasta_fp,
                "dim": dim,
                "global_dim": g_dim,
                "n_accessions": n_all,
            },
            meta_path,
        )
        atomic_save_json(
            {
                "framework": "Bifocal",
                "backbone": backbone,
                "backbone_dtype": backbone_dtype_desc(backbone, device),
                "dim": dim,
                "global_dim": g_dim,
                "n_accessions": n_all,
                "n_unique_seqs": n_uniq,
                "total_residues_all": total_res_all,
                "total_residues_unique": total_res_uniq,
                "model_load_s": round(model_load_s, 2),
                "encode_wall_s": round(enc_wall, 2),
                "total_wall_s": round(time.time() - t_start, 2),
                "peak_gpu_mem_gb": round(peak_gb, 3),
                "index_total_mib": round(idx_bytes / (1024**2), 2),
                "bytes_per_res": round(idx_bytes / max(total_res_all, 1), 4),
            },
            out_dir / "encoding_metrics.json",
        )
        log(f"[Bifocal Encode {backbone}] COMPLETE -> {out_dir} ({idx_bytes / (1024**2):.2f} MiB)")
    except PauseRequested as exc:
        log(f"[PAUSED CLEANLY] {exc} (exiting with code {EXIT_PAUSED})")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        sys.exit(EXIT_PAUSED)


if __name__ == "__main__":
    main()
