#!/usr/bin/env python3
"""Compare retrieval runs. Supply one matched --a/--b pair of run lists per task."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bifocal import atomic_save_json
from bifocal.retrieval_metrics import paired_interval


def read_run(folder, metric):
    summary = json.loads((folder / "summary.json").read_text())
    args = summary["args"]
    key = (args["benchmark"], args["direction"], args["queries"],
           summary["input_sha256"].get("labels.npz", summary["input_sha256"].get("test.tsv")))
    with (folder / "per_query.tsv").open(encoding="utf-8") as f:
        rows = [(row["query_id"], row["group"], float(row[metric]))
                for row in csv.DictReader(f, delimiter="\t") if row.get(metric)]
    if not rows:
        raise ValueError(f"No supported queries for {metric} in {folder}")
    ids, groups, scores = zip(*rows)
    if len(set(ids)) != len(ids) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores or duplicate queries in {folder}")
    return (key, ids, groups), np.asarray(scores)


def compare(a, b, metric, draws, comparisons):
    if len(a) != len(b) and min(len(a), len(b)) != 1:
        raise ValueError("Specify matched seeds in the same order, or one fixed predictor")
    axes = None
    methods = []
    for paths in (a, b):
        values = []
        for path in paths:
            current, scores = read_run(path, metric)
            if axes is not None and current != axes:
                raise ValueError(f"Unpaired task, labels, support or query order in {path}")
            axes = current
            values.append(scores)
        methods.append(np.stack(values))
    left, right = methods
    delta = (left - right).mean(axis=0)
    groups = np.asarray(axes[2])
    result = dict(a=left.mean(axis=1).tolist(), b=right.mean(axis=1).tolist(),
                  difference=float(delta.mean()), queries=len(delta), groups=len(set(groups)),
                  ci95=paired_interval(delta, groups, draws=draws),
                  runs_a=list(map(str, a)), runs_b=list(map(str, b)))
    if comparisons > 1:
        result["adjusted"] = paired_interval(delta, groups, draws=draws, comparisons=comparisons)
    return axes[0], result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("--a", "--b"):
        p.add_argument(name, nargs="+", action="append", type=Path, required=True, help="Run folders in matched seed order")
    p.add_argument("--metric", required=True, help="Per-query field, e.g. sf_map, h_map or region_f1")
    p.add_argument("--draws", type=int, default=3000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    count = len(args.a)
    if count not in (1, 6) or len(args.b) != count or args.draws < 1:
        p.error("Use one pair or the six CATH pairs, with a positive number of draws")
    if args.output.exists():
        p.error("Use a fresh output path")
    tasks, results = zip(*(compare(a, b, args.metric, args.draws, count) for a, b in zip(args.a, args.b)))
    report = dict(metric=args.metric, draws=args.draws, seed=53, tasks=results)
    if count == 6:
        panels = {key[3] for key in tasks}
        if len(panels) != 3 or set(tasks) != {("cath", d, "domains", k) for k in panels for d in ("forward", "reverse")}:
            p.error("Avg6 needs both directions of each of three distinct CATH label panels")
        combined = {}
        for method in ("a", "b"):
            if len({len(res[method]) for res in results}) != 1:
                p.error("Provide the same seeds for each task")
            by_seed = np.mean([res[method] for res in results], axis=0)
            combined[method] = dict(by_seed=by_seed.tolist(), mean=float(by_seed.mean()),
                                    sd=float(by_seed.std(ddof=1)) if len(by_seed) > 1 else None)
        combined["difference"] = float(np.mean([res["difference"] for res in results]))
        combined["ci95"] = np.mean([res["adjusted"] for res in results], axis=0).tolist()
        report["avg6"] = combined
    atomic_save_json(report, args.output)
    print(json.dumps(report.get("avg6", results[0]), indent=2))


if __name__ == "__main__":
    main()
