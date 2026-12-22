"""Learn which MLP neurons to give their updated weights (Section 4).

Every neuron gets a switch between its old and new weights, relaxed with the hard-concrete distribution. The switches
are trained so that the model before RL, with the selected updates, matches the next-token distributions of the model
after RL on that model's own solutions. A shared offset lowers the expected share of open switches from 90% to 5% in
the first half of training and holds it there. Sets of 1%, 5% and 20% are read off the final scores. This is done on
each half of the problems; script 11 scores each set on the other half.

Needs scripts 02 and 03. GPU with 16 GB, about 2 hours on a T4.

    uv run python scripts/10_learn_neuron_masks.py [--limit 4]
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from rlupdate import teacher
from rlupdate.activations import open_stats
from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_NEURONS, load_model, load_state_dict, mlps, set_determinism
from rlupdate.neurons import SETS, matched_random, neuron_strata, pooled_units
from rlupdate.probe import crossfit_halves, load_probe

SIZES = (1, 5, 20)  # percent of neurons
TARGET, START, EPOCHS, LR = 0.05, 0.9, 2, 0.05
BETA, LOW, HIGH = 2 / 3, -0.1, 1.1  # hard-concrete parameters (Louizos et al., 2018)


def sample_switches(score):
    u = torch.rand_like(score).clamp(1e-6, 1 - 1e-6)
    return (torch.sigmoid((u.log() - (1 - u).log() + score) / BETA) * (HIGH - LOW) + LOW).clamp(0, 1)


def expected_open(score):
    return torch.sigmoid(score - BETA * math.log(-LOW / HIGH)).mean()


def offset_for(score, share):
    """The shared offset at which the expected share of open switches is `share`."""
    lo, hi = float(score.min()) - 30, float(score.max()) + 30
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if float(expected_open(score - mid)) > share else (lo, mid)
    return (lo + hi) / 2


class SwitchedModel:
    """The model before RL with switch * (new - old) added to each neuron's gate row, up row and down column."""

    def __init__(self):
        self.model = load_model(BEFORE)
        self.device = next(self.model.parameters()).device
        self.switch = torch.zeros(N_NEURONS, device=self.device)
        new = load_state_dict(AFTER)
        for l, mlp in enumerate(mlps(self.model)):
            update = {k: new[f"model.layers.{l}.mlp.{k}_proj.weight"].float().to(self.device)
                      - getattr(mlp, f"{k}_proj").weight for k in ("gate", "up", "down")}
            mlp.forward = self._forward(mlp, update, slice(l * D_MLP, (l + 1) * D_MLP))
        self.model.train()  # gradient checkpointing needs train mode; the model has no dropout
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _forward(self, mlp, update, here):
        def forward(x):
            m = self.switch[here]
            gate = mlp.gate_proj(x) + m * F.linear(x, update["gate"])
            up = mlp.up_proj(x) + m * F.linear(x, update["up"])
            a = mlp.act_fn(gate) * up
            return mlp.down_proj(a) + F.linear(a * m, update["down"])
        return forward


def learn(switched, targets, ids, seed):
    torch.manual_seed(1 + seed)
    rng = np.random.default_rng(7 + seed)
    order = np.concatenate([rng.permutation(ids) for _ in range(EPOCHS)])
    score = torch.zeros(N_NEURONS, device=switched.device, requires_grad=True)
    optimiser = torch.optim.Adam([score], lr=LR)
    recent = []
    bar = tqdm(order, desc=f"learn on half {'AB'[seed]}", unit="problem")
    for step, i in enumerate(bar):
        share = TARGET + (START - TARGET) * max(0.0, 1 - step / (0.5 * len(order)))
        switched.switch = sample_switches(score - offset_for(score.detach(), share))
        t = targets[i]
        loss = teacher.kl(teacher.answer_logits(switched.model, t["prompt"], t["answer"]), t)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        recent = [*recent[-49:], loss.item()]
        bar.set_postfix(kl=f"{np.mean(recent):.4f}", open=f"{share:.2f}")
    return score.detach().cpu().numpy()


def sets_from_scores(scores: dict[str, np.ndarray], strata) -> dict[str, list[int]]:
    """The highest-scoring neurons of each half, and random sets with the same layers and activity profile."""
    sets = {}
    for h, score in scores.items():
        ranked = np.argsort(-score, kind="stable")
        for p in SIZES:
            chosen = np.sort(ranked[:round(p / 100 * N_NEURONS)])
            rng = np.random.default_rng((310 if p == TARGET * 100 else 400) + (h == "B"))
            sets[f"learned{p}_{h}"] = chosen.tolist()
            sets[f"random{p}_{h}"] = matched_random(strata, chosen, rng).tolist()
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="smoke test: this many problems per half; nothing is saved")
    args = ap.parse_args()
    set_determinism()
    halves = {h: ids[:args.limit] for h, ids in crossfit_halves().items()}
    targets = teacher.distributions(sum(halves.values(), []) if args.limit else None)
    switched = SwitchedModel()
    scores = {h: learn(switched, targets, ids, seed) for seed, (h, ids) in enumerate(halves.items())}
    probe = load_probe()
    strata = neuron_strata(pooled_units(open_stats(BEFORE, probe=probe), probe, probe.rows()))
    sets = sets_from_scores(scores, strata)
    if args.limit:
        print({k: len(v) for k, v in sets.items()})
        return
    SETS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SETS.parent / "scores.npz", **scores)
    SETS.write_text(json.dumps(sets))
    print(f"wrote {SETS}")


if __name__ == "__main__":
    main()
