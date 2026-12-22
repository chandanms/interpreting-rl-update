"""Accuracy of every weight intervention (Sections 4 and 5; Table 3, Figures 3 and 4).

Builds each variant, evaluates it on the 743 main problems, records per-problem results and deletes the weights.
Needs scripts 09 (directions) and 10 (neuron sets). GPU, about 10 minutes per variant on a T4; finished ones are skipped.

    uv run python scripts/11_evaluate_variants.py                              # all variants
    uv run python scripts/11_evaluate_variants.py --only graft_directions_all  # one
"""
import argparse
import shutil

import numpy as np

from rlupdate.checkpoints import device, free_gpu
from rlupdate.olmes import evaluate
from rlupdate.paths import RESULTS
from rlupdate.probe import crossfit_halves, main_problem_ids, read_table, update_table
from rlupdate.variants import VARIANTS, build

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
ap.add_argument("--redo", action="store_true", help="evaluate again even if the table already has the variant")
ap.add_argument("--keep-weights", action="store_true")
args = ap.parse_args()

table = RESULTS / "accuracy" / "interventions.csv"
for name in args.only:
    if table.exists() and name in read_table(table)[1] and not args.redo:
        print(f"{name}: already in {table.name}")
        continue
    correct = {}
    for half in VARIANTS[name].halves:
        ids = main_problem_ids() if not half else crossfit_halves()["B" if half == "A" else "A"]
        run = f"{name}_{half}" if half else name
        weights = build(name, half, device())
        free_gpu()
        correct |= evaluate(run, weights, ids)
        if not args.keep_weights:
            shutil.rmtree(weights)
    update_table(table, name, correct)
    print(f"{name}: {100 * np.mean(list(correct.values())):.1f}%", flush=True)
