"""Mean and peak activation of every neuron pole on every probe item, for three checkpoints (Figure 2; Sections 2, 3).

Teacher forcing in fp32, assistant tokens only. GPU, about 10 minutes and 4 GB of disk per checkpoint.

    uv run python scripts/03_extract_activations.py [--limit 4]
"""
import argparse
import json
import shutil

import numpy as np

from rlupdate.activations import STATS, open_stats, record
from rlupdate.checkpoints import AFTER, BEFORE, CHECKPOINTS, D_MLP, N_LAYERS, SFT, free_gpu, load_model, set_determinism
from rlupdate.paths import ACTIVATIONS, RESULTS
from rlupdate.probe import load_probe

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoints", nargs="+", choices=list(CHECKPOINTS), default=[SFT, BEFORE, AFTER])
ap.add_argument("--limit", type=int, help="smoke test: this many items, written to a separate folder")
args = ap.parse_args()
set_determinism()
probe = load_probe()
rows = probe.rows(args.limit)

for name in args.checkpoints:
    out = ACTIVATIONS / (f"smoke_{name}" if args.limit else name)
    if (out / "meta.json").exists() and not args.limit:
        print(f"{name}: already extracted")
        continue
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    arrays = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=np.float32,
                                           shape=(len(rows), N_LAYERS, D_MLP)) for k in STATS}
    model = load_model(name)
    for i, (_, stats) in enumerate(record(model, probe, rows, name, STATS)):
        for k, v in stats.items():
            arrays[k][i] = v.cpu().numpy()
    for a in arrays.values():
        a.flush()
    (out / "meta.json").write_text(json.dumps({"checkpoint": CHECKPOINTS[name], "item_ids": [probe.ids[r] for r in rows]}))
    del model
    free_gpu()

if not args.limit and all((ACTIVATIONS / n / "meta.json").exists() for n in (SFT, BEFORE, AFTER)):
    out = RESULTS / "activation_change" / "pole_means.npz"  # mean over the worked solutions, for Figure 2
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"{n}_{p}": np.asarray(open_stats(n, probe=probe)[f"{p}_mean"][probe.is_maths], np.float64).mean(0)
                                .astype(np.float32) for n in (SFT, BEFORE, AFTER) for p in ("pos", "neg")})
    print(f"wrote {out}")
