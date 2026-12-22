"""Which way of ranking neurons finds neurons that really were edited? (Section 3)

data/planted_edit.npz holds an edit to the gate weights of 224 neurons in the model after RL: 48 single neurons and 16
groups of 11 that read similar directions. Each edit was scaled so that the neuron's own relative change is about
0.3 (log2), a medium-sized edit. This script applies it, measures activations and counts how many edited neurons land
in the top 1% of units under two rankings. Needs script 03. GPU, about 10 minutes.

    uv run python scripts/08_planted_edit.py
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

from rlupdate.activations import (N_UNITS, UNIT_LAYER, SetMeans, active_units, open_stats, pseudocount, record,
                                  relative_change, set_means, to_units)
from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_LAYERS, N_NEURONS, load_model, mlps, set_determinism
from rlupdate.paths import DATA, RESULTS
from rlupdate.probe import load_probe


def standardise(x, active):
    """z-scores within each layer and unit type, over active units."""
    out = np.zeros(N_UNITS)
    for g in range(4 * N_LAYERS):
        k = (UNIT_LAYER == g) & active
        out[k] = (x[k] - x[k].mean()) / x[k].std()
    return out


def huber_line(x, y, eps=1.35):
    """Robust straight-line fit of y on x."""
    A, w = np.column_stack([x, np.ones_like(x)]), np.ones_like(x)
    fit = np.zeros(2)
    for _ in range(200):
        s = np.sqrt(w)
        new = np.linalg.lstsq(A * s[:, None], y * s, rcond=None)[0]
        if np.all(np.abs(new - fit) <= 1e-12 * (1 + np.abs(fit))):
            break
        fit = new
        r = np.abs(y - A @ fit)
        scale = np.median(r) / 0.6745
        if scale == 0:
            break
        w = np.minimum(1.0, eps * scale / np.maximum(r, 1e-300))
    return new


def difference_score(before, after, arrays, probe):
    """Difference-based ranking: change in mean activation beyond a layer-wide linear drift, maths minus control, in
    units of the sampling noise of the pole's mean before RL."""
    residual = np.empty_like(after)
    for s in range(2):
        for g in range(4 * N_LAYERS):
            k = slice(g * D_MLP, (g + 1) * D_MLP)
            a, b = huber_line(before[s, k], after[s, k])
            residual[s, k] = after[s, k] - (a * before[s, k] + b)
    silent = (before == 0).all(0) & (after == 0).all(0)
    rng, variance = np.random.default_rng(0), np.zeros((2, N_NEURONS))
    for maths in (True, False):
        rows = np.flatnonzero(probe.is_maths == maths)
        weight = np.stack([np.bincount(rng.integers(0, len(rows), len(rows)), minlength=len(rows)) for _ in range(200)]) / len(rows)
        for p, key in enumerate(("pos_mean", "neg_mean")):
            x = np.asarray(arrays[key][rows], np.float64).reshape(len(rows), -1)
            for i in tqdm(range(0, N_NEURONS, D_MLP), desc=f"noise {key}", leave=False):
                variance[p, i:i + D_MLP] += (weight @ x[:, i:i + D_MLP]).var(0, ddof=1)
    noise = np.sqrt(variance).reshape(2, N_LAYERS, D_MLP)
    floor = np.nanquantile(np.where(noise > 0, noise, np.nan), 0.001, axis=2, keepdims=True)
    noise = np.tile(np.maximum(noise, floor).reshape(-1), 2)  # the gate-open and gate-closed units share a pole's noise
    return np.where(silent, 0, residual[0] - residual[1]) / noise


def found(score, active, neurons, top=0.01):
    """Share of edited neurons with at least one unit in the top 1% of active units."""
    ranked = np.argsort(-np.where(active, np.abs(score), -np.inf), kind="stable")[:int(top * active.sum())]
    return float(np.isin(neurons, ranked % N_NEURONS).mean())


def compare(before, edited, arrays, probe, neurons):
    c = pseudocount(before)
    active = active_units(before, edited, c)
    return {"relative_change": found(standardise(relative_change(edited, before, c), active), active, neurons),
            "difference": found(difference_score(before, edited, arrays, probe), active, neurons)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    set_determinism()
    probe = load_probe()
    arrays = open_stats(BEFORE, probe=probe)
    edit = np.load(DATA / "planted_edit.npz")
    model = load_model(AFTER)
    for n, size in zip(edit["neuron"], edit["size"]):
        w = mlps(model)[n // D_MLP].gate_proj.weight
        w[n % D_MLP] += torch.tensor(size, dtype=w.dtype, device=w.device) * torch.tensor(
            edit["direction"][n // D_MLP], dtype=w.dtype, device=w.device)
    means = SetMeans()
    for row, stats in record(model, probe, probe.rows(), "edited model"):
        means.add(bool(probe.is_maths[row]), to_units(stats))
    out = compare(set_means(arrays, probe, probe.rows()), means.result(), arrays, probe, edit["neuron"])
    out = {"n_edited": len(edit["neuron"]), "found_in_top_1pct": out}
    f = RESULTS / "activation_change" / "planted_edit.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
