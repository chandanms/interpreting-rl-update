"""Every weight intervention in the post, by name.

    graft_*   start from the model before RL and add part of the RL update
    revert_*  start from the model after RL and undo part of it

Neuron variants copy the published bf16 weights of whole neurons. Direction variants are computed in fp32 and saved in
fp16, the precision used for evaluation. Learned neuron sets come in two versions, A and B: a set learned on one half
of the problems is scored on the other half.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from typing import Callable

import torch

from . import directions as d
from .checkpoints import AFTER, BEFORE, load_state_dict, path_of
from .neurons import copy_neurons, load_sets
from .paths import MODELS


@dataclass(frozen=True)
class Variant:
    revert: bool = False
    part: Callable | None = None    # directions: (update, basis, name) -> the part to add or remove
    scope: str = "all"              # directions: "mlp" or "all" matrices
    neurons: str | None = None      # neurons: a set name, or "all"

    @property
    def halves(self) -> tuple[str, ...]:
        return ("A", "B") if self.neurons not in (None, "all") else ("",)


VARIANTS: dict[str, Variant] = {
    # reference points, evaluated the same way as the interventions
    "before": Variant(),
    "after": Variant(revert=True),
    # Section 4: neurons
    "graft_mlp": Variant(neurons="all"),
    "revert_mlp": Variant(revert=True, neurons="all"),
    **{f"graft_{s}{p}": Variant(neurons=f"{s}{p}") for p in (1, 5, 20) for s in ("learned", "random")},
    "revert_learned20": Variant(revert=True, neurons="learned20"),
    "revert_random20": Variant(revert=True, neurons="random20"),
    # Section 5: selected directions and random directions with the same singular values
    "graft_directions_mlp": Variant(part=d.selected, scope="mlp"),
    "graft_random_directions_mlp": Variant(part=d.random_directions(), scope="mlp"),
    "revert_directions_mlp": Variant(revert=True, part=d.selected, scope="mlp"),
    "revert_random_directions_mlp": Variant(revert=True, part=d.random_directions(), scope="mlp"),
    "graft_directions_all": Variant(part=d.selected),
    "graft_random_directions_all": Variant(part=d.random_directions()),
    "graft_random_directions_all_seed1": Variant(part=d.random_directions(1)),
    "revert_directions_all": Variant(revert=True, part=d.selected),
    "revert_random_directions_all": Variant(revert=True, part=d.random_directions()),
    # Section 5: other parts of the update
    "graft_top1_all": Variant(part=d.top(1)),
    "graft_top1_rescaled_all": Variant(part=d.top(1, rescale=True)),
    "graft_rest_mlp": Variant(part=d.rest, scope="mlp"),
    "graft_scaled_all": Variant(part=d.scaled),
    # Figure 3 only
    "graft_top16_mlp": Variant(part=d.top(16), scope="mlp"),
    "graft_random16_mlp": Variant(part=d.random_subspace(16), scope="mlp"),
}


@torch.no_grad()
def edited_matrices(v: Variant, before: dict, after: dict, bases: dict, dev="cpu"):
    """Yield (parameter name, edited matrix in fp32) for a direction variant."""
    for tag, key in d.matrices(v.scope):
        a, b = before[key].to(dev).float(), after[key].to(dev).float()
        part = v.part(b - a, bases[tag], tag)
        yield key, (b - part) if v.revert else (a + part)


def state_dict(name: str, half: str = "", dev="cpu") -> dict[str, torch.Tensor]:
    v = VARIANTS[name]
    before, after = load_state_dict(BEFORE), load_state_dict(AFTER)
    base, donor = (after, before) if v.revert else (before, after)
    if v.part is not None:
        out = {k: w.half() for k, w in base.items()}
        for key, w in edited_matrices(v, before, after, d.load_bases(), dev):
            out[key] = w.half().cpu()
        return out
    if v.neurons == "all":
        return {k: donor[k] if ".mlp." in k else w for k, w in base.items()}
    if v.neurons:
        copy_neurons(base, donor, load_sets()[f"{v.neurons}_{half}"])
    return base


def build(name: str, half: str = "", dev="cpu"):
    """Write a variant as a Hugging Face model directory. About 3 GB; delete it after use."""
    out = MODELS / "variants" / (f"{name}_{half}" if half else name)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in path_of(BEFORE).iterdir():  # config and tokenizer
        if f.is_file() and f.suffix not in (".bin", ".safetensors") and not f.name.endswith(".index.json"):
            shutil.copy(f.resolve(), out / f.name)
    torch.save({k: w.contiguous() for k, w in state_dict(name, half, dev).items()}, out / "pytorch_model.bin")
    (out / "variant.json").write_text(json.dumps({"variant": name, "half": half}))
    return out
