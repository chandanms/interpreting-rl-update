"""How many neurons write along each direction of the update? (Section 5.3)

The value an MLP writes along a unit direction u is s = sum_i a_i (d_i . u), a sum over neurons with activation a_i and
output weights d_i. A neuron's share is its part of sum_t s_t^2 over the maths answer tokens, and the shares sum to 1.
Compares the eight leading directions of each down-projection update with random mixtures of the neurons' output
weights. Needs script 09. GPU, about 5 minutes.

    uv run python scripts/14_direction_neurons.py [--limit 4]
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_LAYERS, load_model, load_state_dict, mlps, set_determinism
from rlupdate.directions import load_bases
from rlupdate.paths import RESULTS
from rlupdate.probe import load_probe

N = 8  # directions of each kind per layer


def write_directions(bases) -> torch.Tensor:
    """[layer, d_model, 2N]: the update's leading output directions, then random ones."""
    before, out = load_state_dict(BEFORE), []
    for l in range(N_LAYERS):
        w = before[f"model.layers.{l}.mlp.down_proj.weight"].float()
        mix = torch.randn(D_MLP, N, generator=torch.Generator().manual_seed(1000 + l))
        u = torch.cat([bases[f"{l}.mlp.down_proj"]["Q"][:, :N], (w / w.norm(dim=0)) @ mix], 1)
        out.append(u / u.norm(dim=0))
    return torch.stack(out)


def summarise(shares: np.ndarray) -> dict:
    """shares [layer, neuron, 2N]. "net": the largest single share. "half": how many neurons it takes to account for half
    of the absolute contributions."""
    net = shares.max(1)
    size = -np.sort(-np.abs(shares), axis=1)
    half = (np.cumsum(size, 1) < size.sum(1, keepdims=True) / 2).sum(1) + 1
    kinds = {"update": slice(0, N), "random": slice(N, 2 * N)}
    return {
        "median_neurons_for_half": {k: float(np.median(half[:, s])) for k, s in kinds.items()},
        "by_layer": [{k: {"largest_net_share": float(np.median(net[l, s])), "neurons_for_half": float(np.median(half[l, s]))}
                      for k, s in kinds.items()} for l in range(N_LAYERS)],
        "neuron_2915": max(({"direction": j, "share": float(shares[14, 2915, j])} for j in range(N)), key=lambda r: r["share"])}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="smoke test: this many texts")
    args = ap.parse_args()
    set_determinism()
    probe, model = load_probe(), load_model(AFTER)
    dev = next(model.parameters()).device
    u = write_directions(load_bases()).to(dev)
    weight = [mlp.down_proj.weight.T @ u[l] for l, mlp in enumerate(mlps(model))]  # each neuron's d_i . u
    shares = torch.zeros(N_LAYERS, D_MLP, 2 * N, dtype=torch.float64, device=dev)
    mask = {}

    def hook(l):
        def pre(module, args_):
            a = args_[0][0][mask["now"]]
            shares[l] += a.double().T @ (a @ weight[l]).double()
        return pre
    for l, mlp in enumerate(mlps(model)):
        mlp.down_proj.register_forward_pre_hook(hook(l))
    for row in tqdm([r for r in probe.rows(args.limit) if probe.is_maths[r]], desc="contributions", unit="text"):
        ids, mask["now"] = probe.tokens(row, dev)
        model(input_ids=ids, use_cache=False)
    shares *= torch.stack(weight).double()
    shares /= shares.sum(1, keepdim=True)

    out = summarise(shares.cpu().numpy())
    d = RESULTS / "directions"
    (d / ("neurons_smoke.json" if args.limit else "neurons.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps({"layer 14": out["by_layer"][14], "neurons for half": out["median_neurons_for_half"],
                      "neuron 2915": out["neuron_2915"]}, indent=1))


if __name__ == "__main__":
    main()
