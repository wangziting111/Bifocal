"""Cross-query confidence of a fixed CATH Reverse winner, not a reranker."""
from __future__ import annotations

import numpy as np


def operating_points(scores, correct, positive, cal, weights):
    """Strict calibration threshold and retrospective tie-interpolated rates."""
    neg = cal & ~positive
    order = np.argsort(-scores[neg])
    mass = weights[neg][order].cumsum()
    cutoff = scores[neg][order[mass.searchsorted(mass[-1] // 100, side="right")]]
    test = ~cal
    order = np.argsort(-scores[test])
    ranked = scores[test][order]
    start = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    accepted = ranked[start] > cutoff

    def counts(row):
        return np.add.reduceat((weights[test] * row[test])[order], start)

    negative = counts(~positive)
    yes = counts(correct)
    wrong = counts(~correct)
    npos = int(weights[test & positive].sum())
    nneg = int(negative.sum())
    c, n, w = yes.cumsum(), negative.cumsum(), wrong.cumsum()
    if min(npos, nneg, c[-1], w[-1]) <= 0:
        raise ValueError("Open-set evaluation requires orphans, positive queries and correct winners on test")
    rates = np.array([.005, .01, .02]) * nneg
    j = n.searchsorted(rates, side="right")
    matched = (c[j] - yes[j] * (n[j] - rates) / negative[j]) / npos
    # AP/AUROC predict correctness of top-1, so incorrectly identified positives
    # count against these two metrics, but are not orphans in the FAR denominator.
    return dict(cutoff=float(cutoff) if np.isfinite(cutoff) else None, top1=int(c[-1]),
                dir=float(yes[accepted].sum() / npos), far=float(negative[accepted].sum() / nneg),
                matched_005=float(matched[0]), matched_010=float(matched[1]), matched_020=float(matched[2]),
                auroc=float((w[-1] - w + .5 * wrong) @ yes / (float(c[-1]) * w[-1])),
                ap=float((c / np.maximum(c + w, 1)) @ yes / c[-1]))


def _confidence(s, g, lengths, cal, positive, correct, weight):
    """Fit the two unsupervised length corrections on calibration orphans only."""
    neg = cal & ~positive
    weights = weight[neg] / weight[neg].sum()

    def slope(x, y):
        centered = (x[neg] - weights @ x[neg]) * weights
        return (centered @ y[neg]) / (centered @ x[neg])

    def standardize(x):
        center = weights @ x[neg]
        scale = np.sqrt(weights @ ((x[neg] - center) ** 2))
        return (x - center) / scale

    if np.min(s) <= 0 or np.min(lengths) <= 0:
        raise ValueError("Length calibration needs positive winner scores and lengths")
    product, shorter = np.log(lengths.prod(axis=1)), np.log(lengths.min(axis=1))
    with np.errstate(invalid="raise", divide="raise"):
        beta = slope(product, s)
        gamma = slope(shorter, np.log(s))
        ka = s - beta * product
        u, v = standardize(ka), standardize(g)
    # The supervised control alone uses calibration labels and a unit L2 penalty.
    design = np.column_stack([np.ones(len(s)), u, v])
    x, w, y = design[cal], weight[cal], correct[cal]
    coeff = np.zeros(3)
    penalty = np.diag([0., 1., 1.])
    for _ in range(40):
        p = 1 / (1 + np.exp(-(x @ coeff)))
        h = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(h, x.T @ (w * (y - p)) - penalty @ coeff)
        coeff += step
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise ValueError("Supervised calibration did not converge")
    return dict(winner_sw=s, ka=ka, power=s / np.exp(gamma * shorter), joint_neg=u + v,
                joint_supervised=design @ coeff), dict(beta=float(beta), gamma=float(gamma), logistic=coeff.tolist())


def evaluate_open_set(records, draws=0):
    cal = np.array([r["split"] == "calibration" for r in records])
    positive = np.array([r["positives"] > 0 for r in records])
    correct = np.array([bool(r["correct"]) for r in records])
    groups = np.asarray([r["group"] for r in records])
    if not np.any(cal & ~positive) or np.intersect1d(groups[cal], groups[~cal]).size:
        raise ValueError("Need calibration orphans and disjoint calibration/test groups")
    base = np.asarray([r["score"] if r["score"] is not None else -np.inf for r in records])
    fused = all(r["winner_global"] is not None and r["winner_local"] is not None for r in records)
    if fused:
        local = np.array([r["winner_local"] for r in records])
        global_scores = np.array([r["winner_global"] for r in records])
        lengths = np.array([[r["query_length"], r["target_length"]] for r in records], float)

    def evaluate(weights):
        scores = {"raw": base}
        parameters = {}
        if fused:
            extra, parameters = _confidence(local, global_scores, lengths, cal, positive, correct, weights)
            scores.update(extra)
            if "self_norm" in records[0]:
                scores["self_norm"] = np.array([r["self_norm"] for r in records])
        return {name: operating_points(x, correct, positive, cal, weights) for name, x in scores.items()}, parameters

    weights = np.ones(len(records), int)
    point, parameters = evaluate(weights)
    report = dict(calibration_orphans=int((cal & ~positive).sum()), test_orphans=int((~cal & ~positive).sum()),
                  test_positive=int((~cal & positive).sum()), parameters=parameters, methods=point)
    if draws:
        rng = np.random.default_rng(53)
        metrics = [m for m in point["raw"] if m not in ("cutoff", "top1")]
        samples = np.empty((draws, len(point), len(metrics)))
        clusters = [(mask, *np.unique(groups[mask], return_inverse=True)) for mask in (cal, ~cal)]
        for b in range(draws):
            for mask, names, codes in clusters:
                n = len(names)
                weights[mask] = np.bincount(rng.integers(n, size=n), minlength=n)[codes]
            fit, _ = evaluate(weights)
            samples[b] = [[values[m] for m in metrics] for values in fit.values()]
        for key, cube in (("ci95", samples), ("difference_from_raw_ci95", samples - samples[:, :1])):
            ci = np.quantile(cube, [.025, .975], axis=0)
            report[key] = {name: dict(zip(metrics, ci[:, i].T.tolist())) for i, name in enumerate(point)}
    return report
