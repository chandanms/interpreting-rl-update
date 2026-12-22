"""Token-by-token activations of the 685 studied poles before and after RL (Section 2). GPU, about 10 minutes.

    uv run python scripts/04_trace_firings.py [--limit 4]
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

from rlupdate.checkpoints import AFTER, BEFORE, free_gpu, load_model, load_tokenizer, mlps, set_determinism
from rlupdate.firings import CLASSES, TRACES, classify, load_poles, neuron_columns
from rlupdate.probe import load_probe

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="smoke test: this many texts")
args = ap.parse_args()
set_determinism()
probe, tok = load_probe(), load_tokenizer()
columns = neuron_columns(load_poles())
by_layer = {l: [n for ll, n in columns if ll == l] for l in sorted({l for l, _ in columns})}
rows = probe.rows(args.limit)
traces = {int(r): {} for r in rows}
out = TRACES.with_name("traces_smoke") if args.limit else TRACES

for label, name in (("before", BEFORE), ("after", AFTER)):
    model = load_model(name)
    dev = next(model.parameters()).device
    seen, mask = {}, None

    def keep(key, layer):
        index = torch.tensor(by_layer[layer], device=dev)

        def hook(module, args, out=None):
            value = args[0] if out is None else out  # down_proj's input, or gate_proj's output
            seen[key, layer] = value[0][mask][:, index]
        return hook

    for l in by_layer:
        mlps(model)[l].down_proj.register_forward_pre_hook(keep("activation", l))
        mlps(model)[l].gate_proj.register_forward_hook(keep("gate", l))
    for row in tqdm(traces, desc=label, unit="item"):
        ids, mask = probe.tokens(row, dev)
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        for key, field in (("activation", label), ("gate", f"gate_{label}")):
            traces[row][field] = torch.cat([seen[key, l] for l in by_layer], 1).half().cpu().numpy()
    del model
    free_gpu()

out.mkdir(parents=True, exist_ok=True)
for row, trace in traces.items():
    ids, mask = probe.tokens(row)
    position = torch.nonzero(mask).flatten()
    tokens = [tok.decode([int(t)]) for t in ids[0, position]]
    cls = [CLASSES.index(c) for c in classify(tokens, bool(probe.is_maths[row]))]
    np.savez(out / f"{probe.ids[row]}.npz", position=position.numpy(), token_class=np.array(cls, np.int8), **trace)
(out / "columns.json").write_text(json.dumps(columns))
print(f"wrote {len(traces)} files to {out}")
