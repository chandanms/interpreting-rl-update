"""Neuron activations: poles, gate-open and gate-closed firing, and relative activation changes.

A neuron's activation is the input to its layer's down_proj: SiLU(gate) * up. Its positive and negative parts
are its two poles. Splitting each pole by whether the gate is open gives four units per neuron:
    0  positive, open     1  negative, open     2  positive, closed     3  negative, closed
Stored statistics are per item, over the assistant tokens. A unit's flat index is
    unit * N_NEURONS + layer * D_MLP + neuron.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from tqdm import tqdm

from .checkpoints import D_MLP, N_LAYERS, N_NEURONS, mlps
from .paths import ACTIVATIONS

MEANS = ("pos_mean", "neg_mean", "closed_pos_mean", "closed_neg_mean")
STATS = MEANS + ("pos_max", "neg_max")
N_UNITS = 4 * N_NEURONS
UNIT_LAYER = np.arange(N_UNITS) // D_MLP      # which (unit, layer) group each flat index belongs to


# ------------------------------------------------------------------ capture
def pole_stats(a: torch.Tensor, gate: torch.Tensor, stats=MEANS) -> dict[str, torch.Tensor]:
    """Statistics of activations a [T, D] given the gate pre-activations [T, D]."""
    n = a.shape[0]
    pos, neg, closed = a.clamp(min=0), (-a).clamp(min=0), gate < 0
    out = {"pos_mean": pos.sum(0) / n, "neg_mean": neg.sum(0) / n,
           "closed_pos_mean": (pos * closed).sum(0) / n, "closed_neg_mean": (neg * closed).sum(0) / n}
    if "pos_max" in stats:
        out |= {"pos_max": pos.amax(0), "neg_max": neg.amax(0)}
    return out


class PoleRecorder:
    """Hooks that reduce every MLP's activations to pole statistics during a forward pass."""

    def __init__(self, model, stats=MEANS):
        self.stats, self.mask, self.out, self.gate = stats, None, {}, {}
        self.handles = []
        for l, mlp in enumerate(mlps(model)):
            self.handles += [mlp.gate_proj.register_forward_hook(self._gate(l)),
                             mlp.down_proj.register_forward_pre_hook(self._down(l))]

    def _gate(self, l):
        def hook(module, args, out):
            self.gate[l] = out[0][self.mask]
        return hook

    def _down(self, l):
        def hook(module, args):
            for k, v in pole_stats(args[0][0][self.mask], self.gate.pop(l), self.stats).items():
                self.out[k][l] = v
        return hook

    def start(self, mask):
        self.mask = mask
        self.out = {k: torch.empty(N_LAYERS, D_MLP, device=mask.device) for k in self.stats}

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def record(model, probe, rows, desc="", stats=MEANS, on_text=None):
    """Yield (row, statistics) for each probe item, read by the model with teacher forcing.
    on_text is called with each item's answer mask before the forward pass, for hooks that need it."""
    dev = next(model.parameters()).device
    rec = PoleRecorder(model, stats)
    try:
        for row in tqdm(rows, desc=desc, unit="item"):
            ids, mask = probe.tokens(row, dev)
            rec.start(mask)
            if on_text:
                on_text(mask)
            model(input_ids=ids, use_cache=False)
            yield int(row), rec.out
    finally:
        rec.close()


# ------------------------------------------------------------------ stored arrays
def open_stats(name: str, stats=MEANS, probe=None) -> dict[str, np.ndarray]:
    """Memory-mapped [item, layer, neuron] arrays written by 03_extract_activations.py."""
    d = ACTIVATIONS / name
    if not (d / "meta.json").exists():
        raise SystemExit(f"No activations for {name}. Run scripts/03_extract_activations.py first.")
    if probe is not None and json.loads((d / "meta.json").read_text())["item_ids"] != probe.ids:
        raise RuntimeError(f"{d} was extracted from a different probe set")
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in stats}


def check_reproduces(model, name, probe, rows) -> None:
    """The unedited model must reproduce the stored activations bit for bit."""
    ref = open_stats(name, probe=probe)
    for row, got in record(model, probe, rows, f"check {name}"):
        for k in MEANS:
            if not np.array_equal(got[k].cpu().numpy(), ref[k][row]):
                raise SystemExit(f"{name}: item {probe.ids[row]} does not reproduce the stored {k}. Extract the "
                                 "activations again on this machine.")


# ------------------------------------------------------------------ units and relative change
def to_units(stats: dict) -> torch.Tensor | np.ndarray:
    """Four units per neuron from the pole statistics: [..., layer, neuron] -> [..., N_UNITS], float64."""
    if torch.is_tensor(stats["pos_mean"]):
        p, n, cp, cn = (stats[k].double() for k in MEANS)
        return torch.stack([(p - cp).clamp(min=0), (n - cn).clamp(min=0), cp, cn]).reshape(-1)
    p, n, cp, cn = (np.asarray(stats[k], np.float64) for k in MEANS)
    x = np.stack([np.maximum(p - cp, 0), np.maximum(n - cn, 0), cp, cn], axis=-3)
    return x.reshape(*x.shape[:-3], N_UNITS)


class SetMeans:
    """Running mean of the units over maths items and over control items."""

    def __init__(self):
        self.sum, self.n = {True: 0.0, False: 0.0}, {True: 0, False: 0}

    def add(self, is_maths: bool, units):
        self.sum[is_maths] = self.sum[is_maths] + units
        self.n[is_maths] += 1

    def result(self) -> np.ndarray:
        """[2, N_UNITS]: maths, control."""
        return np.stack([np.asarray(torch.as_tensor(self.sum[s]).cpu()) / self.n[s] for s in (True, False)])


def set_means(arrays: dict, probe, rows, chunk: int = 32) -> np.ndarray:
    """[2, N_UNITS] unit means over the maths and control items among `rows`."""
    out = []
    for s in (True, False):
        r = np.asarray(rows)[probe.is_maths[rows] == s]
        total = np.zeros(N_UNITS)
        for i in range(0, len(r), chunk):
            total += to_units({k: arrays[k][r[i:i + chunk]] for k in MEANS}).sum(0)
        out.append(total / len(r))
    return np.stack(out)


def pseudocount(before: np.ndarray, rel: float = 0.1) -> np.ndarray:
    """A small offset per unit: a tenth of the median activity before RL in its layer."""
    base = before.mean(0)
    medians = np.median(base.reshape(4 * N_LAYERS, D_MLP), axis=1)
    return np.repeat(rel * np.maximum(medians, 1e-12), D_MLP)


def active_units(before: np.ndarray, after: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Units whose mean reaches the offset in either set, before or after."""
    return np.maximum(before, after).max(0) >= c


def relative_change(new: np.ndarray, old: np.ndarray, c: np.ndarray) -> np.ndarray:
    """log2 fold change on maths minus log2 fold change on control texts."""
    lfc = np.log2(new + c) - np.log2(old + c)
    return lfc[0] - lfc[1]
