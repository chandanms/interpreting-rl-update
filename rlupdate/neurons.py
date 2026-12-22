"""Neuron sets: which neurons a learned mask selects, their matched random controls, and copying their weights."""
from __future__ import annotations

import json

import numpy as np
import torch

from .activations import set_means
from .checkpoints import D_MLP, N_LAYERS, N_NEURONS
from .paths import RESULTS

SETS = RESULTS / "neuron_masks" / "sets.json"
LAYER = np.arange(N_NEURONS) // D_MLP


def load_sets() -> dict[str, list[int]]:
    if not SETS.exists():
        raise SystemExit("The neuron sets have not been learned yet. Run scripts/10_learn_neuron_masks.py first.")
    return json.loads(SETS.read_text())


def neuron_strata(units: np.ndarray) -> np.ndarray:
    """layer x activity decile x gate-open quintile of each neuron, from its four units' mean activity [4, N]."""
    activity = units.sum(0)
    is_open = units[:2].sum(0) / np.maximum(activity, 1e-30)
    decile, quintile = np.zeros(N_NEURONS, int), np.zeros(N_NEURONS, int)
    for l in range(N_LAYERS):
        s = LAYER == l
        decile[s] = np.searchsorted(np.quantile(activity[s], np.linspace(0, 1, 11)[1:-1]), activity[s], "right")
        quintile[s] = np.searchsorted(np.quantile(is_open[s], np.linspace(0, 1, 6)[1:-1]), is_open[s], "right")
    return LAYER * 100 + decile * 10 + quintile


def pooled_units(arrays, probe, rows) -> np.ndarray:
    """[4, N] mean activity over all `rows`, maths and control together."""
    maths = probe.is_maths[rows]
    m = set_means(arrays, probe, rows)
    return (m * np.array([maths.sum(), (~maths).sum()])[:, None]).sum(0).reshape(4, -1) / len(rows)


def matched_random(strata: np.ndarray, chosen: np.ndarray, rng) -> np.ndarray:
    """A random set outside `chosen` with the same count in every stratum (coarser strata if one runs out)."""
    taken = np.zeros(N_NEURONS, bool)
    taken[chosen] = True
    picks = []
    for s, count in zip(*np.unique(strata[chosen], return_counts=True)):
        for level in (1, 10, 100):
            pool = np.flatnonzero((strata // level == s // level) & ~taken)
            if len(pool) >= count:
                break
        pick = rng.choice(pool, count, replace=False)
        taken[pick] = True
        picks.append(pick)
    return np.sort(np.concatenate(picks))


def copy_neurons(sd: dict, donor: dict, neurons) -> None:
    """Give the neurons the donor's weights: gate row, up row and down column."""
    neurons = np.asarray(neurons)
    for l in range(N_LAYERS):
        idx = torch.as_tensor(neurons[neurons // D_MLP == l] % D_MLP)
        if len(idx):
            key = f"model.layers.{l}.mlp.{{}}_proj.weight"
            for k in ("gate", "up"):
                sd[key.format(k)][idx] = donor[key.format(k)][idx]
            sd[key.format("down")][:, idx] = donor[key.format("down")][:, idx]
