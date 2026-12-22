"""Do the selected directions reproduce RL's activation changes? (Section 5.2)

Grafts the selected directions, or the rest of the update, into the model before RL and measures how far each moves the
activations along the observed change. Needs scripts 03 and 09. GPU, about 15 minutes.

    uv run python scripts/13_direction_activations.py [--limit 4]
"""
import argparse
import json

import torch

from rlupdate import directions
from rlupdate.activations import (SetMeans, active_units, check_reproduces, open_stats, pseudocount, record,
                                  relative_change, set_means, to_units)
from rlupdate.checkpoints import AFTER, BEFORE, load_model, load_state_dict, set_determinism
from rlupdate.paths import RESULTS
from rlupdate.probe import load_probe
from rlupdate.stats import projection_share
from rlupdate.variants import Variant, edited_matrices

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="smoke test: this many texts")
args = ap.parse_args()
set_determinism()
probe = load_probe()
rows = probe.rows(args.limit)

before = set_means(open_stats(BEFORE, probe=probe), probe, rows)
after = set_means(open_stats(AFTER, probe=probe), probe, rows)
c = pseudocount(before)
active = active_units(before, after, c)
total = relative_change(after, before, c)[active]

model = load_model(BEFORE)
check_reproduces(model, BEFORE, probe, rows[:4])
dev, bases = next(model.parameters()).device, directions.load_bases()
sds = load_state_dict(BEFORE), load_state_dict(AFTER)
out = {"n_texts": len(rows)}
for name, part in (("selected_directions", directions.selected), ("rest_of_update", directions.rest)):
    with torch.no_grad():  # both variants edit the same 112 matrices, so the second overwrites the first
        for key, w in edited_matrices(Variant(part=part), *sds, bases, dev):
            model.get_parameter(key).copy_(w)
    means = SetMeans()
    for row, stats in record(model, probe, rows, name):
        means.add(bool(probe.is_maths[row]), to_units(stats))
    out[name] = projection_share(relative_change(means.result(), before, c)[active], total)

f = RESULTS / "activation_change" / ("direction_grafts_smoke.json" if args.limit else "direction_grafts.json")
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
