"""Shared evaluation utilities used by the ICU replication and the protocol
comparison (04-06). The diabetes scripts 01-03 are left unchanged."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

from common import COST_FN, COST_FP, N_BOOT, SEED


class Boot:
    """Cluster bootstrap via integer sample weights (resamples whole groups)."""

    def __init__(self, groups, B=N_BOOT, seed=SEED):
        self.codes, uniq = pd.factorize(np.asarray(groups))
        self.n, self.B, self.seed = len(uniq), B, seed

    def ci(self, fn, *arrays):
        point = fn(*arrays, None)
        rng = np.random.default_rng(self.seed)
        vals = []
        for _ in range(self.B):
            w = np.bincount(rng.integers(0, self.n, self.n), minlength=self.n)[self.codes]
            try:
                vals.append(fn(*arrays, w))
            except ValueError:
                vals.append(np.nan)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return point, lo, hi


def _w(w, n):
    return np.ones(n) if w is None else w


def auroc(y, s, w):
    return roc_auc_score(y, s, sample_weight=w)


def auprc(y, s, w):
    return average_precision_score(y, s, sample_weight=w)


def brier(y, s, w):
    return brier_score_loss(y, s, sample_weight=w)


def recall_fn(y, pred, w):
    w = _w(w, len(y))
    den = (w * y).sum()
    if den == 0:
        raise ValueError
    return (w * y * pred).sum() / den


def fpr_fn(y, pred, w):
    w = _w(w, len(y))
    return (w * (1 - y) * pred).sum() / (w * (1 - y)).sum()


def precision_fn(y, pred, w):
    w = _w(w, len(y))
    den = (w * pred).sum()
    if den == 0:
        raise ValueError
    return (w * y * pred).sum() / den


def cost_fn(y, pred, w, ratio=COST_FN):
    """Expected cost per 1,000 cases: FP costs COST_FP, FN costs `ratio`."""
    w = _w(w, len(y))
    fp = (w * (1 - y) * pred).sum()
    fn = (w * y * (1 - pred)).sum()
    return 1000 * (COST_FP * fp + ratio * fn) / w.sum()


def best_threshold(y, s, ratio=COST_FN):
    """Threshold minimising expected cost on (validation) scores."""
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 401)))
    costs = [cost_fn(y, (s >= t).astype(int), None, ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


def fmt(t):
    if not isinstance(t, tuple):
        return ""
    if np.isnan(t[0]):
        return "n/a"
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
