#!/usr/bin/env python3
"""Evaluate the SCOPe40 structural probes on a frozen Bifocal index (paper: ProstT5 s42).

Models are additive one-hot readouts. N denotes Foldseek native 3Di, P denotes
relative position, terminal distance and log length, and Dual uses H1 and H2.
All intervals are pointwise paired percentiles from resampling held-out folds.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from bifocal import BifocalIndex, atomic_save_json
from bifocal.probe_data import BINARY, REGRESSION, SEED, load_sites

POSITION = ("relative", "terminal", "length")
CONTROLS = {"": (), "N+": ("N",), "P+": POSITION, "P+AA+": ("AA", *POSITION), "P+N+": (*POSITION, "N")}
HEADS = {"H1": ("H1",), "H2": ("H2",), "Dual": ("H1", "H2")}
MODELS = {"N": ("N",)}
MODELS.update({prefix + head: control + features for prefix, control in CONTROLS.items()
               for head, features in HEADS.items()})
CONTRASTS = [("Dual", "N")]
for prefix in CONTROLS:
    CONTRASTS.extend((prefix + left, prefix + right)
                     for left, right in (("Dual", "H1"), ("Dual", "H2"), ("H2", "H1")))


def predict(columns: dict, y: np.ndarray, train: np.ndarray, binary: bool) -> np.ndarray:
    """Fit on labeled training sites only; unseen categories contribute zero."""
    if not train.any() or train.all():
        raise ValueError("Both fit and evaluation sites are required")
    fit_y = y[train]
    if binary and len(np.unique(fit_y)) != 2:
        raise ValueError("Logistic fitting requires both classes")
    x = np.column_stack(list(columns.values()))
    encoder = OneHotEncoder(handle_unknown="ignore")
    fit = encoder.fit_transform(x[train])
    test = encoder.transform(x[~train])
    offsets = np.cumsum([0] + [len(levels) for levels in encoder.categories_])
    blocks = {name: np.arange(offsets[i], offsets[i + 1]) for i, name in enumerate(columns)}
    if not binary:
        # All ridge fits are principal subproblems of the same regularized Gram matrix.
        mean = fit_y.mean()
        gram = (fit.T @ fit).toarray()
        gram.flat[::len(gram) + 1] += 1.0
        rhs = fit.T @ (fit_y - mean)
    models = list(MODELS.values())
    if "predicted" in columns:
        models.append(("predicted",))
    predictions = np.empty((test.shape[0], len(models)))
    for k, features in enumerate(models):
        cols = np.concatenate([blocks[name] for name in features])
        if binary:
            model = LogisticRegression(C=1.0, fit_intercept=True, class_weight=None,
                                       solver="newton-cholesky", tol=1e-9, max_iter=100)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(fit[:, cols], fit_y)
            predictions[:, k] = model.decision_function(test[:, cols])
        else:
            coef = np.linalg.solve(gram[np.ix_(cols, cols)], rhs[cols])
            predictions[:, k] = mean + test[:, cols] @ coef
    return predictions


def fold_weights(count: int, draws: int) -> np.ndarray:
    """Row zero is the original sample; subsequent rows are paired fold multiplicities."""
    sample = np.random.default_rng(SEED).integers(count, size=(draws, count))
    weights = np.ones((draws + 1, count))
    for i, draw in enumerate(sample, 1):
        weights[i] = np.bincount(draw, minlength=count)
    return weights


def pooled_auc(y: np.ndarray, pred: np.ndarray, fold: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool all sites, including cross-fold pairs and half ties, on every bootstrap draw."""
    positive = y == 1
    fp, fn = fold[positive], fold[~positive]
    if not len(fp) or not len(fn):
        raise ValueError("Pooled AUROC requires both classes on the held-out sites")
    n = weights.shape[1]
    pairs = (weights @ np.bincount(fp, minlength=n)) * (weights @ np.bincount(fn, minlength=n))
    if np.any(pairs == 0):
        # A small data set can have resamples with only one class; omit jointly across models.
        weights, pairs = weights[pairs > 0], pairs[pairs > 0]
    wins = np.empty((n, n))
    result = np.empty((len(weights), pred.shape[1]))
    for k, scores in enumerate(pred.T):
        pos, neg = scores[positive], scores[~positive]
        for j in range(n):
            ordered = np.sort(neg[fn == j])
            rank = 0.5 * (ordered.searchsorted(pos, "left") + ordered.searchsorted(pos, "right"))
            wins[:, j] = np.bincount(fp, weights=rank, minlength=n)
        # Repeated folds contribute multiplicity on both axes, also within the same fold.
        result[:, k] = ((weights @ wins) * weights).sum(axis=1) / pairs
    return result


def fold_correlations(y: np.ndarray, pred: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use one common set of defined correlations across models, weighted equally by fold."""
    rows, retained = [], []
    for label in np.unique(fold):
        select = fold == label
        truth, values = y[select], pred[select]
        if len(truth) < 2 or truth.std() <= 1e-12 or np.any(values.std(axis=0) <= 1e-12):
            continue
        truth -= truth.mean()
        values -= values.mean(axis=0)
        rows.append((truth @ values) / (np.linalg.norm(truth) * np.linalg.norm(values, axis=0)))
        retained.append(label)
    if not retained:
        raise ValueError("No evaluation fold with defined Pearson r for every model")
    return np.asarray(rows), np.asarray(retained)


def interval(values: np.ndarray) -> dict:
    lo, hi = np.percentile(values[1:], (2.5, 97.5))
    return {"estimate": float(values[0]), "lo95": float(lo), "hi95": float(hi)}


def evaluate_target(name: str, columns: dict, labels: np.ndarray, train: np.ndarray, folds: np.ndarray) -> dict:
    binary = name in BINARY
    observed = np.isfinite(labels)
    fit = train[observed]
    test = observed & ~train
    y, fold = labels[test], folds[test]
    pred = predict({key: values[observed] for key, values in columns.items()}, labels[observed], fit, binary)
    names, codes = np.unique(fold, return_inverse=True)
    if binary:
        retained = names
        scores = pooled_auc(y, pred, codes, fold_weights(len(names), 1000))
    else:
        r, retained = fold_correlations(y, pred, fold)
        scores = (fold_weights(len(r), 5000) @ r) / len(r)
    if len(scores) <= 1 or not np.isfinite(scores).all():
        raise ValueError(f"Undefined bootstrap scores for {name}")
    models = list(MODELS)
    if "predicted" in columns:
        models.append("predicted")
    by_model = dict(zip(models, scores.T))
    return {
        "metric": "pooled_auroc" if binary else "fold_mean_pearson_r",
        "fit_sites": int(fit.sum()), "evaluation_sites": len(y),
        "scored_sites": int(np.isin(fold, retained).sum()), "scored_folds": len(retained),
        "omitted_folds": np.setdiff1d(names, retained).tolist(), "valid_draws": len(scores) - 1,
        "scores": {key: interval(values) for key, values in by_model.items()},
        "differences": {f"{left} - {right}": interval(by_model[left] - by_model[right])
                        for left, right in CONTRASTS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="sites.npz from prepare_probes.py")
    parser.add_argument("--index", type=Path, required=True, help="Bifocal index of SCOPe40 test.fasta")
    parser.add_argument("--output", type=Path, required=True, help="JSON scores and paired 95%% intervals")
    args = parser.parse_args()
    columns, targets, train, folds = load_sites(args.data, BifocalIndex.load(args.index))
    results = {}
    for name in REGRESSION + BINARY:
        try:
            results[name] = evaluate_target(name, columns, targets[name], train, folds)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    atomic_save_json({"seed": SEED, "predicted_3di_reference": "predicted" in columns,
                      "targets": results}, args.output)


if __name__ == "__main__":
    main()
