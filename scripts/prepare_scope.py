#!/usr/bin/env python3
"""Build SCOPe40 inputs. Run split first, then 3di, gtalign and embed in any order."""
from __future__ import annotations

import argparse
from pathlib import Path

from bifocal.scope_data import prepare_3di, prepare_embeddings, prepare_gtalign, prepare_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    split = stages.add_parser("split", help="Extract ordered training/test domains, TM scores and dev splits")
    split.add_argument("--plmsearch-dir", type=Path, required=True,
                       help="Extracted PLMSearch v1.0.0 directory containing train/scope40_train and scope_test")
    split.add_argument("--allow-custom-split", action="store_true",
                       help="Skip published FASTA checksum and count checks for custom PLMSearch-format data. "
                            "The TM matrix must follow train/scope40_train/protein.fasta exactly.")
    three_di = stages.add_parser("3di", help="Generate native Foldseek 3Di labels for H1")
    three_di.add_argument("--foldseek", default="foldseek", help="Foldseek executable")
    three_di.add_argument("--threads", type=int, default=1)
    gtalign = stages.add_parser("gtalign", help="Generate H2 correspondences with GTalign 1.1.2")
    gtalign.add_argument("--gtalign", default="gtalign", help="GTalign executable")
    for stage in (three_di, gtalign):
        stage.add_argument("--structures", type=Path, required=True,
                           help="Extracted SCOPe pdbstyle-sel-gs-bib-40-2.01 tree of .ent or .pdb domains")
    embed = stages.add_parser("embed", help="Extract frozen per-residue and mean-pooled PLM embeddings")
    embed.add_argument("--config", type=Path, required=True, help="Backbone training YAML")
    embed.add_argument("--model-path", type=Path, help="Override paths.backbone_model from config")
    embed.add_argument("--device", default="cuda", help="Torch device, e.g. cuda:0 or cpu")
    embed.add_argument("--max-batch", type=int, default=128, help="Upper bound on the length-aware batch size")
    for stage in (split, three_di, gtalign, embed):
        stage.add_argument("--out-dir", type=Path, required=True,
                           help="Shared directory for this backbone's training files, e.g. data/prostt5")
    args = parser.parse_args()
    if args.stage == "split":
        prepare_split(args.plmsearch_dir, args.out_dir, published=not args.allow_custom_split)
    elif args.stage == "3di":
        prepare_3di(args.out_dir, args.structures, args.foldseek, args.threads)
    elif args.stage == "gtalign":
        prepare_gtalign(args.out_dir, args.structures, args.gtalign)
    else:
        prepare_embeddings(args.out_dir, args.config, args.model_path, args.device, args.max_batch)


if __name__ == "__main__":
    main()
