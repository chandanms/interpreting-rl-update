"""Shares of the accuracy gain, bootstrap intervals and small statistics."""
from __future__ import annotations

import numpy as np

N_BOOT = 2000


def interval(values) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


class Gain:
    """Accuracy effects as a share of the gain from `before` to `after`, with paired bootstrap intervals.

    graft:  (acc - before) / gain, the share recovered by adding part of the update
    revert: (after - acc) / gain,  the share lost by undoing part of it
    """

    def __init__(self, before, after, n_boot: int = N_BOOT):
        self.before, self.after = np.asarray(before, float), np.asarray(after, float)
        rng, n = np.random.default_rng(0), len(self.before)
        self.samples = [rng.integers(0, n, n) for _ in range(n_boot)]

    def _share(self, x, idx, revert):
        gain = self.after[idx].mean() - self.before[idx].mean()
        return ((self.after[idx].mean() - x[idx].mean()) if revert else (x[idx].mean() - self.before[idx].mean())) / gain

    def share(self, x, revert: bool = False) -> dict:
        every = np.arange(len(x))
        return {"share": float(self._share(x, every, revert)),
                "ci": interval([self._share(x, b, revert) for b in self.samples])}

    def difference(self, x, controls, revert: bool = False) -> dict:
        """Share of x minus the mean share of one or more controls."""
        controls = controls if isinstance(controls, (list, tuple)) else [controls]

        def f(idx):
            return self._share(x, idx, revert) - np.mean([self._share(c, idx, revert) for c in controls])
        return {"diff": float(f(np.arange(len(x)))), "ci": interval([f(b) for b in self.samples])}


def mean_interval(values, n_boot: int = N_BOOT) -> dict:
    """Mean with a 95% bootstrap interval (missing values dropped)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    means = v[np.random.default_rng(0).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, .025)), "hi": float(np.quantile(means, .975)),
            "n": len(v)}


def wilson(correct) -> dict:
    """Accuracy with a 95% Wilson interval."""
    n, p, z = len(correct), float(np.mean(correct)), 1.959964
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"acc": p, "lo": float(centre - half), "hi": float(centre + half)}


def projection_share(part, total) -> float:
    """(part . total) / (total . total): progress along the total change, not variance explained."""
    return float((part * total).sum() / (total ** 2).sum())
