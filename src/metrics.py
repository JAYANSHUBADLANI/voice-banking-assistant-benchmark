"""Metrics: word error rate, accuracy, macro F1, bootstrap intervals, McNemar."""

from __future__ import annotations

import math

import numpy as np


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) of a minimum edit alignment."""
    n, m = len(ref), len(hyp)
    # cost, S, D, I for each cell
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            c, s, d, ins = dp[i - 1][j - 1]
            best = (c + 1, s + 1, d, ins)
            c, s, d, ins = dp[i - 1][j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, ins)
            c, s, d, ins = dp[i][j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, ins + 1)
            dp[i][j] = best
    _, s, d, ins = dp[n][m]
    return s, d, ins


def corpus_wer(refs: list[str], hyps: list[str]) -> dict:
    """Corpus WER: total edits over total reference words (inputs already normalised)."""
    S = D = I = N = 0
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = r.split(), h.split()
        s, d, i = edit_counts(rw, hw)
        S, D, I, N = S + s, D + d, I + i, N + len(rw)
    return {"wer": (S + D + I) / N if N else 0.0, "sub": S, "del": D, "ins": I, "ref_words": N}


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def macro_f1(y_true, y_pred, labels) -> float:
    """Macro F1 over the fixed label list. Predictions outside it count as wrong."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1s = []
    for lab in labels:
        tp = np.sum((y_pred == lab) & (y_true == lab))
        fp = np.sum((y_pred == lab) & (y_true != lab))
        fn = np.sum((y_pred != lab) & (y_true == lab))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def bootstrap_ci(y_true, y_pred, stat, n_boot=2000, seed=0, alpha=0.05) -> tuple[float, float]:
    """Percentile bootstrap interval, resampling recordings with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat(y_true[idx], y_pred[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact two-sided McNemar test on paired per-item correctness.

    b = items A got right and B got wrong, c = the reverse. Under the null each
    discordant item is a fair coin, so p = two-sided binomial tail at 0.5.
    """
    a, bb = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"b": b, "c": c, "p": min(1.0, 2 * tail)}


def paired_diff_ci(correct_a, correct_b, n_boot=2000, seed=0, alpha=0.05) -> tuple[float, float, float]:
    """Accuracy of A minus accuracy of B on the same items, with a paired bootstrap interval."""
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    rng = np.random.default_rng(seed)
    vals = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def holm(pvals) -> list[float]:
    """Holm step-down adjusted p-values, in the original order."""
    p = np.asarray(pvals, float)
    order, m, running = np.argsort(p), len(p), 0.0
    out = np.empty(m)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def bootstrap_acc_f1(y_true, y_pred, labels, n_boot=2000, seed=0, alpha=0.05) -> dict:
    """Same intervals as bootstrap_ci for accuracy and macro F1, computed from one
    confusion matrix per resample instead of comparing strings every time."""
    code = {lab: i for i, lab in enumerate(labels)}
    k = len(labels) + 1  # last row and column hold anything outside the label list
    cell = np.array([code.get(t, k - 1) * k + code.get(p, k - 1) for t, p in zip(y_true, y_pred)])
    rng, n = np.random.default_rng(seed), len(cell)
    cm = np.stack([np.bincount(cell[rng.integers(0, n, n)], minlength=k * k) for _ in range(n_boot)])
    cm = cm.reshape(n_boot, k, k)
    tp = np.einsum("bii->bi", cm)[:, :-1]
    denom = (cm.sum(axis=2) + cm.sum(axis=1))[:, :-1]
    f1 = np.where(denom == 0, 0.0, 2 * tp / np.maximum(denom, 1)).mean(axis=1)
    q = [alpha / 2, 1 - alpha / 2]
    return {"accuracy": tuple(np.quantile(tp.sum(axis=1) / n, q)), "macro_f1": tuple(np.quantile(f1, q))}
