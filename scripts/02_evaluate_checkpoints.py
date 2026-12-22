"""Accuracy of the model before RL and of every RL checkpoint (Figure S1).

Runs on all 1,146 cleaned GSM1k problems and records the 743 in the main split. The generations of the first and last
checkpoints are also used by scripts 10 and 12. GPU, about 10 minutes per checkpoint on a T4.

    uv run python scripts/02_evaluate_checkpoints.py [--only dpo rl1_step_2600]
"""
import argparse

import numpy as np

from rlupdate.checkpoints import CHECKPOINTS, SFT, path_of
from rlupdate.olmes import evaluate, problems
from rlupdate.paths import RESULTS
from rlupdate.probe import main_problem_ids, update_table

names = [n for n in CHECKPOINTS if n != SFT]
ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=names, default=names)
for name in ap.parse_args().only:
    correct = evaluate(f"checkpoint_{name}", path_of(name), list(problems()))
    update_table(RESULTS / "accuracy" / "checkpoints.csv", name, correct)
    print(f"{name}: {100 * np.mean([correct[i] for i in main_problem_ids()]):.1f}% on the main split", flush=True)
