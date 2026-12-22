"""Does a neuron's activation change because its inputs changed or because its own weights did? (Section 3)

Computes every neuron's activation for the four combinations of input and input weights, before or after RL, and
projects each part onto the full activation change. GPU, about 15 minutes.

    uv run python scripts/07_input_swap.py [--limit 4]
"""
import argparse
import json

import torch
import torch.nn.functional as F

from rlupdate.activations import (MEANS, SetMeans, active_units, pole_stats, pseudocount, record,
                                  relative_change, to_units)
from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_LAYERS, free_gpu, load_model, load_state_dict, mlps, set_determinism
from rlupdate.paths import RESULTS
from rlupdate.probe import load_probe
from rlupdate.stats import projection_share

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="smoke test: this many texts")
args = ap.parse_args()
set_determinism()
probe = load_probe()
rows = probe.rows(args.limit)


def run(name, other):
    """Mean units of `name` with its own input weights, and with `other`'s input weights on the same inputs."""
    model = load_model(name)
    dev = next(model.parameters()).device
    donor = load_state_dict(other)
    weights = [[donor[f"model.layers.{l}.mlp.{k}_proj.weight"].float().to(dev) for k in ("gate", "up")]
               for l in range(N_LAYERS)]
    del donor
    swapped = {k: torch.empty(N_LAYERS, D_MLP, device=dev) for k in MEANS}
    mask = {}

    def hook(l):
        def pre(module, inputs):
            gate_w, up_w = weights[l]
            gate = F.linear(inputs[0], gate_w)
            a = mlps(model)[l].act_fn(gate) * F.linear(inputs[0], up_w)
            for k, v in pole_stats(a[0][mask["now"]], gate[0][mask["now"]]).items():
                swapped[k][l] = v
        return pre
    for l, mlp in enumerate(mlps(model)):
        mlp.gate_proj.register_forward_pre_hook(hook(l))
    own_means, swapped_means = SetMeans(), SetMeans()
    for row, own in record(model, probe, rows, f"{name}, {other} input weights", on_text=lambda m: mask.update(now=m)):
        own_means.add(bool(probe.is_maths[row]), to_units(own))
        swapped_means.add(bool(probe.is_maths[row]), to_units(swapped))
    return own_means.result(), swapped_means.result()


# m[weights, input]
m = {}
m["before", "before"], m["after", "before"] = run(BEFORE, AFTER)
free_gpu()
m["after", "after"], m["before", "after"] = run(AFTER, BEFORE)

c = pseudocount(m["before", "before"])
active = active_units(m["before", "before"], m["after", "after"], c)


def change(new, old):
    return relative_change(m[new], m[old], c)[active]


total = change(("after", "after"), ("before", "before"))
# each part is averaged over the two orders of making the two changes
inputs = (change(("before", "after"), ("before", "before")) + change(("after", "after"), ("after", "before"))) / 2
own = (change(("after", "before"), ("before", "before")) + change(("after", "after"), ("before", "after"))) / 2
out = {"n_texts": len(rows), "active_units": int(active.sum()), "share_from_inputs": projection_share(inputs, total),
       "share_from_own_weights": projection_share(own, total)}
f = RESULTS / "activation_change" / ("input_swap_smoke.json" if args.limit else "input_swap.json")
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
