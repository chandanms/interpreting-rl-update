"""Which singular directions of the update stand out above rounding? (Section 5.1)

The checkpoints are stored in bf16. For each of the 112 weight matrices, this simulates a change with no structure:
Gaussian noise, rounded to bf16, that alters the same fraction of entries as RL did. Directions of the real update are
kept if their singular value exceeds the largest one of the simulated change (scaled to the update's size).

By default the counts found for the post are used (data/direction_counts.json). --recount repeats the simulation; it
draws different noise, so a count can differ by one or so. GPU, about 4 minutes; also runs on CPU.

    uv run python scripts/09_select_directions.py [--recount]
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_NEURONS, device, load_state_dict, set_determinism
from rlupdate.directions import BASES, matrices, selected, writes
from rlupdate.paths import DATA


def rounded_change(w, noise):
    return (w + noise).to(torch.bfloat16).float() - w


def rounding_baseline(w, dw, seed: int) -> float:
    """Largest singular value of a structure-free change, scaled to the size of dw."""
    gen = torch.Generator().manual_seed(seed)
    changed = float((dw != 0).float().mean())
    sample = w.reshape(-1)[torch.randint(0, w.numel(), (1_000_000,), generator=gen).to(w.device)]
    z = torch.randn(sample.shape, generator=gen).to(w.device)
    lo, hi = -30.0, 5.0  # log2 of the noise scale
    for _ in range(40):
        mid = (lo + hi) / 2
        enough = float((rounded_change(sample, z * 2 ** mid) != 0).float().mean()) >= changed
        lo, hi = (lo, mid) if enough else (mid, hi)
    simulated = rounded_change(w, torch.randn(w.shape, generator=gen).to(w.device) * 2 ** ((lo + hi) / 2))
    return float(torch.linalg.svdvals(simulated)[0] * dw.norm() / simulated.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recount", action="store_true", help="repeat the rounding simulation")
    args = ap.parse_args()
    set_determinism()
    dev = device()
    before, after = load_state_dict(BEFORE), load_state_dict(AFTER)
    published = json.loads((DATA / "direction_counts.json").read_text())
    bases, table = {}, {}
    energy = {"total": np.zeros(N_NEURONS), "selected": np.zeros(N_NEURONS)}

    for i, (tag, key) in enumerate(tqdm(matrices(), desc="matrices")):
        w = before[key].to(dev).float()
        dw = after[key].to(dev).float() - w
        U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
        k = int((S > rounding_baseline(w, dw, i)).sum()) if args.recount else published[tag]
        keep = min(len(S), max(2 * k, 64))
        q = U[:, :keep] if writes(tag) else Vh[:keep].T
        s2 = S.double() ** 2
        b = {"Q": q.cpu().contiguous(), "s": S[:keep].cpu(), "k": k, "fro": float(s2.sum().sqrt()),
             "fro_kept": float(s2[:k].sum().sqrt())}
        bases[tag] = b
        table[tag] = {"k": k, "k_post": published[tag], "energy": float(s2.sum()), "energy_selected": float(s2[:k].sum()),
                      "energy_top16": float(s2[:16].sum())}
        if ".mlp." in tag:  # squared change of each neuron's weights
            l = int(tag.split(".")[0])
            for name, m in (("total", dw), ("selected", selected(dw, b, tag))):
                energy[name][l * D_MLP:(l + 1) * D_MLP] += (m.double() ** 2).sum(0 if writes(tag) else 1).cpu().numpy()

    BASES.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bases, BASES)
    (BASES.parent / "matrices.json").write_text(json.dumps(table, indent=1))
    np.savez_compressed(BASES.parent / "neuron_energy.npz", **{k: v.astype(np.float32) for k, v in energy.items()})
    for group in ("mlp", "self_attn"):
        rows = [r for t, r in table.items() if f".{group}." in t]
        print(f"{group}: median {np.median([r['k'] for r in rows]):.0f} directions per matrix, "
              f"{sum(r['energy_selected'] for r in rows) / sum(r['energy'] for r in rows):.0%} of the squared change")


if __name__ == "__main__":
    main()
