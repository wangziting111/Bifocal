#!/usr/bin/env python3
"""End-to-end Bifocal multi-scale search and optional Top-k traceback CLI.

Supports:
  - Query input from raw FASTA (--query-fasta + --config) or pre-encoded index (--query-index)
  - Coupled-seed local retrieval (joint2_g3) + whole-protein cosine retrieval union
  - Dual+AA (BLOSUM62, default) or Dual-only (--no-aa) Smith-Waterman reranking
  - Length-Adaptive Fusion (--fusion laf, default) or equal-weight baseline (--fusion equal)
  - Optional on-demand Top-k traceback (--traceback-topk K) for residue alignments and domain spans
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bifocal.backbones import BackboneRunner, encode_item_list
from bifocal.blosum62 import sequence_to_aa_indices
from bifocal.fusion import DEFAULT_FUSION, FUSION_MODES
from bifocal.io_utils import checkpoint_fingerprint, clean_aa, read_fasta
from bifocal.models import load_global_checkpoint, load_head1_checkpoint, load_head2_checkpoint
from bifocal.prefilter import BifocalIndex, BifocalSearchEngine
from bifocal.sw_engine import pack_tokens


def resolve_head_ckpts(ckpt_dir: Path) -> tuple[Path, Path, Path]:
    paths = (
        ckpt_dir / "global_projector.pt",
        ckpt_dir / "head1_tokenizer.pt",
        ckpt_dir / "head2_tokenizer.pt",
    )
    for label, p in zip(("global", "head1", "head2"), paths):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label} checkpoint: {p}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search a Bifocal protein index (multi-scale retrieval + optional traceback)."
    )
    parser.add_argument("--db-index", type=Path, required=True, help="Target Bifocal index directory")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Bifocal checkpoint directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query-fasta", type=Path, help="Query protein FASTA (requires --config)")
    group.add_argument("--query-index", type=Path, help="Pre-encoded Bifocal query index directory")
    parser.add_argument("--config", type=Path, default=None, help="Backbone YAML config (required with --query-fasta)")
    parser.add_argument("--model-path", type=Path, default=None, help="Optional override for frozen PLM path")
    parser.add_argument("--output-tsv", type=Path, required=True, help="Output TSV file of ranked hits")
    parser.add_argument("--no-aa", action="store_true", help="Disable BLOSUM62 AA scores (use Dual alone)")
    parser.add_argument("--w2", type=float, default=None, help="Override H2 weight from calibration.json")
    parser.add_argument("--gap-open", type=float, default=None, help="Override gap open penalty from calibration.json")
    parser.add_argument("--gap-extend", type=float, default=None, help="Override gap extend penalty from calibration.json")
    parser.add_argument("--aa-weight", type=float, default=None, help="Override BLOSUM62 weight from calibration.json")
    parser.add_argument("--fusion", choices=FUSION_MODES, default=DEFAULT_FUSION, help="Fusion rule (default: %(default)s)")
    parser.add_argument("--target-stride", type=int, default=2)
    parser.add_argument("--k-local", type=int, default=1000)
    parser.add_argument("--k-global", type=int, default=500)
    parser.add_argument("--top-m", type=int, default=32)
    parser.add_argument("--top-out", type=int, default=50)
    parser.add_argument("--query-batch-size", type=int, default=512, help="Queries per search batch (bounds global matrix RAM)")
    parser.add_argument("--traceback-topk", type=int, default=0, help="Run SW traceback on top-K hits")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if args.query_batch_size <= 0:
        parser.error("--query-batch-size must be positive")

    use_aa = not args.no_aa
    db_index = BifocalIndex.load(args.db_index)
    ckpt_fp = checkpoint_fingerprint(args.ckpt_dir)

    if args.query_fasta is not None:
        if args.config is None:
            parser.error("--config is required when encoding --query-fasta on the fly")
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        q_backbone = str(cfg["backbone"])
        if db_index.meta and "backbone" in db_index.meta and db_index.meta["backbone"] != q_backbone:
            raise ValueError(
                f"Query config backbone ({q_backbone!r}) != database index backbone ({db_index.meta['backbone']!r})"
            )
        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        g_ckpt, h1_ckpt, h2_ckpt = resolve_head_ckpts(args.ckpt_dir)
        model_path = args.model_path if args.model_path is not None else Path(cfg["paths"]["backbone_model"])
        q_ids, smap = read_fasta(args.query_fasta)
        clean_seqs = [clean_aa(smap[qid]) for qid in q_ids]
        for qid, seq in zip(q_ids, clean_seqs):
            if not seq:
                raise ValueError(f"Query sequence {qid!r} has zero residues after sanitization")
        items = sorted([(i, s) for i, s in enumerate(clean_seqs)], key=lambda x: len(x[1]), reverse=True)
        gm, _ = load_global_checkpoint(g_ckpt, device)
        h1, _ = load_head1_checkpoint(h1_ckpt, device)
        h2, _ = load_head2_checkpoint(h2_ckpt, device)
        runner = BackboneRunner(q_backbone, model_path, device)
        res_map, _ = encode_item_list(items, runner, gm, h1, h2, device=device)
        del runner, gm, h1, h2
        if device.type == "cuda":
            torch.cuda.empty_cache()
        q_global = np.stack([res_map[i][1].astype(np.float32) for i in range(len(q_ids))], axis=0)
        q1, q_offs = pack_tokens([res_map[i][2] for i in range(len(q_ids))])
        q2, _ = pack_tokens([res_map[i][3] for i in range(len(q_ids))])
        q_aa, _ = pack_tokens([sequence_to_aa_indices(s) for s in clean_seqs])
    else:
        q_idx = BifocalIndex.load(args.query_index)
        if q_idx.meta and "ckpt_fingerprint" in q_idx.meta and q_idx.meta["ckpt_fingerprint"] != ckpt_fp:
            raise ValueError(
                f"Query index {args.query_index} was encoded with a different checkpoint than {args.ckpt_dir}"
            )
        if (
            q_idx.meta and db_index.meta
            and "backbone" in q_idx.meta and "backbone" in db_index.meta
            and q_idx.meta["backbone"] != db_index.meta["backbone"]
        ):
            raise ValueError(
                f"Query index backbone ({q_idx.meta['backbone']!r}) != database index backbone ({db_index.meta['backbone']!r})"
            )
        q_ids = q_idx.target_ids
        q_global = q_idx.global_vecs
        q1, q2, q_offs, q_aa = q_idx.z1, q_idx.z2, q_idx.offsets, q_idx.aa

    engine = BifocalSearchEngine.from_checkpoint_dir(
        db_index,
        args.ckpt_dir,
        use_aa=use_aa,
        target_stride=args.target_stride,
        threads=args.threads,
        fusion_mode=args.fusion,
        w2=args.w2,
        gap_open=args.gap_open,
        gap_extend=args.gap_extend,
        aa_weight=args.aa_weight,
    )

    nq = len(q_ids)
    tot_ms = {k: 0.0 for k in ("seed", "global", "union", "sw16", "fuse_tb", "total")}
    tot_fallbacks = 0
    tot_cands = 0.0

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output_tsv.open("w", encoding="utf-8") as f:
            header = ["query_id", "rank", "target_id", "fused_score", "global_score", "local_score"]
            if args.traceback_topk > 0:
                header.extend(["q_start", "q_end", "t_start", "t_end", "alignment_ops"])
            f.write("\t".join(header) + "\n")

            for start in range(0, nq, args.query_batch_size):
                stop = min(start + args.query_batch_size, nq)
                r0, r1 = int(q_offs[start]), int(q_offs[stop])
                sub_offs = np.ascontiguousarray(q_offs[start : stop + 1] - r0, dtype=np.int64)
                hits_list, bt = engine.search_batch(
                    q_global[start:stop],
                    q1[r0:r1],
                    q2[r0:r1],
                    sub_offs,
                    q_aa=None if (not use_aa or q_aa is None) else q_aa[r0:r1],
                    k_local=args.k_local,
                    k_global=args.k_global,
                    top_m=args.top_m,
                    top_out=args.top_out,
                    traceback_topk=args.traceback_topk,
                )
                bsz = stop - start
                for k in tot_ms:
                    tot_ms[k] += float(bt[f"ms_per_query_{k}"]) * bsz
                tot_fallbacks += int(bt["int16_fallbacks"])
                tot_cands += float(bt["mean_candidates"]) * bsz

                for qid, hits in zip(q_ids[start:stop], hits_list):
                    for rank, h in enumerate(hits, 1):
                        row = [
                            qid, str(rank), h.target_id,
                            f"{h.fused_score:.6f}", f"{h.global_score:.6f}", f"{h.local_score:.2f}",
                        ]
                        if args.traceback_topk > 0:
                            row.extend([
                                "" if h.q_start is None else str(h.q_start),
                                "" if h.q_end is None else str(h.q_end),
                                "" if h.t_start is None else str(h.t_start),
                                "" if h.t_end is None else str(h.t_end),
                                "" if h.alignment_ops is None else h.alignment_ops,
                            ])
                        f.write("\t".join(row) + "\n")
    finally:
        engine.close()

    denom = max(nq, 1)
    timing = {
        "scoring_mode": "dual_aa" if use_aa else "dual",
        "fusion_mode": args.fusion,
        "n_queries": nq,
        "ms_per_query_seed": round(tot_ms["seed"] / denom, 3),
        "ms_per_query_global": round(tot_ms["global"] / denom, 3),
        "ms_per_query_union": round(tot_ms["union"] / denom, 3),
        "ms_per_query_sw16": round(tot_ms["sw16"] / denom, 3),
        "ms_per_query_fuse_tb": round(tot_ms["fuse_tb"] / denom, 3),
        "ms_per_query_total": round(tot_ms["total"] / denom, 3),
        "int16_fallbacks": tot_fallbacks,
        "b_star": engine.b_star,
        "mean_candidates": round(tot_cands / denom, 1),
    }
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
