"""Do the strongest firings carry the accuracy gain? (Section 3.1)

While the model solves the problems, every MLP computes each neuron with its old and its new weights on the same input.
At each token, a rule decides which of the two contributions is written to the residual stream:
    strong          new weights where the updated neuron's activation is in the top or bottom 3% of its distribution
    all_but_strong  new weights everywhere else
    random          new weights at random tokens, about as often as "strong" for each neuron
    revert_*        the model after RL, with old weights at the strong (or random) tokens
Needs script 02. GPU, about 1.5 hours per rule on a T4; finished answers are kept.

    uv run python scripts/12_strong_firings.py [--limit 4]
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from rlupdate import teacher
from rlupdate.checkpoints import (AFTER, BEFORE, D_MLP, N_LAYERS, free_gpu, load_model, load_state_dict, load_tokenizer,
                                  mlps, set_determinism)
from rlupdate.olmes import exact_match, problems, prompts
from rlupdate.paths import RESULTS
from rlupdate.probe import load_probe, main_problem_ids, read_jsonl, update_table

# rule -> (starting model, tokens selected, use the new weights where NOT selected)
RULES = {"before": (BEFORE, "none", False), "all_mlp": (BEFORE, "all", False), "strong": (BEFORE, "strong", False),
         "all_but_strong": (BEFORE, "strong", True), "random": (BEFORE, "random", False),
         "revert_strong": (AFTER, "strong", True), "revert_random": (AFTER, "random", True)}
MAX_NEW_TOKENS, BATCH = 512, 16
N_CALIBRATION = 100  # problems used to measure how often each neuron fires strongly

ap = argparse.ArgumentParser()
ap.add_argument("--rules", nargs="+", choices=list(RULES), default=list(RULES))
ap.add_argument("--limit", type=int, help="smoke test: this many problems, results in a separate folder")
args = ap.parse_args()
OUT = RESULTS / ("strong_firings_smoke" if args.limit else "strong_firings")
OUT.mkdir(parents=True, exist_ok=True)
set_determinism()


class TwoWeightMLPs:
    """A model whose MLPs choose, per token and neuron, between the old and the new contribution."""

    def __init__(self, start, dtype, cutoffs, random_tokens):
        self.model = load_model(start, dtype)
        self.dev = next(self.model.parameters()).device
        self.low, self.high = (c.to(self.dev, dtype) for c in cutoffs)
        self.random_tokens, self.rule, self.positions, self.replaced = random_tokens, ("none", False), None, {}
        self.model.model.register_forward_pre_hook(self._keep_positions, with_kwargs=True)
        sds = [load_state_dict(n) for n in (BEFORE, AFTER)]
        for l, mlp in enumerate(mlps(self.model)):
            old, new = ([sd[f"model.layers.{l}.mlp.{k}_proj.weight"].to(self.dev, dtype) for k in ("gate", "up", "down")]
                        for sd in sds)
            mlp.forward = self._forward(l, mlp.act_fn, old, new)

    def _keep_positions(self, module, a, kw):
        self.positions = kw.get("position_ids")

    def selected(self, select, l, a_new):
        """Which contributions a rule picks: [batch, tokens, neurons]."""
        if select == "strong":
            return (a_new >= self.high[l]) | (a_new <= self.low[l])
        if select == "random":
            p = self.positions if self.positions is not None else torch.arange(a_new.shape[1], device=self.dev)[None]
            return self.random_tokens[l][p.expand(len(a_new), -1).clamp(0, self.random_tokens.shape[1] - 1)]
        return torch.full_like(a_new, select == "all", dtype=torch.bool)

    def _forward(self, l, act, old, new):
        def forward(x):
            a_old, a_new = (act(F.linear(x, g)) * F.linear(x, u) for g, u, _ in (old, new))
            select, invert = self.rule
            use = self.selected(select, l, a_new)
            use = (~use if invert else use).to(x.dtype)
            for name in self.replaced:  # only while counting
                self.replaced[name].append(float(self.selected(name, l, a_new)[0, self.answer].float().mean()))
            return F.linear(a_old * (1 - use), old[2]) + F.linear(a_new * use, new[2])
        return forward


def hook_activations(model, fn):
    return [m.down_proj.register_forward_pre_hook(lambda module, a, l=l: fn(l, a[0][0])) for l, m in enumerate(mlps(model))]


@torch.no_grad()
def cutoffs():
    """3rd and 97th percentile of each updated neuron's activation, from a quarter of the probe's answer tokens."""
    f = OUT / "cutoffs.pt"
    if f.exists():
        return torch.load(f)
    probe, model = load_probe(), load_model(AFTER)
    dev = next(model.parameters()).device
    kept, rng, take = [[] for _ in range(N_LAYERS)], np.random.default_rng(0), {}
    hook_activations(model, lambda l, a: kept[l].append(a[take["now"]].half().cpu()))
    for row in tqdm(probe.rows(args.limit), desc="cutoffs", unit="text"):
        ids, mask = probe.tokens(row, dev)
        tokens = torch.nonzero(mask).flatten().cpu().numpy()
        take["now"] = torch.tensor(tokens[rng.random(len(tokens)) < 0.25], device=dev)
        model(input_ids=ids[:, :tokens[-1] + 1], use_cache=False)
    del model
    free_gpu()
    out = torch.empty(2, N_LAYERS, D_MLP)
    for l in range(N_LAYERS):
        x = torch.cat(kept[l])
        kept[l] = None
        for i in range(0, D_MLP, 1024):
            s = x[:, i:i + 1024].to(dev).float().sort(0).values
            for j, q in enumerate((0.03, 0.97)):
                p = q * (len(s) - 1)
                lo, hi = int(np.floor(p)), int(np.ceil(p))
                out[j, l, i:i + 1024] = s[lo] + (s[hi] - s[lo]) * (p - lo)
    torch.save(out, f)
    return out


@torch.no_grad()
def strong_rate(cut, solutions):
    """How often each neuron is past its cutoffs on the updated model's own solutions, prompt included."""
    f = OUT / "strong_rate.npy"
    if f.exists():
        return np.load(f)
    model = load_model(AFTER, torch.float16)
    dev = next(model.parameters()).device
    low, high = (c.to(dev, torch.float16) for c in cut)
    count, total = torch.zeros(N_LAYERS, D_MLP, dtype=torch.float64, device=dev), 0

    def add(l, a):
        count[l] += ((a >= high[l]) | (a <= low[l])).sum(0)
    hook_activations(model, add)
    for prompt, answer in tqdm(list(solutions.values())[:N_CALIBRATION], desc="strong rate", unit="problem"):
        model(input_ids=torch.tensor([prompt + answer], device=dev), use_cache=False)
        total += len(prompt) + len(answer)
    del model
    free_gpu()
    rate = (count / total).cpu().numpy()
    np.save(f, rate)
    return rate


def random_table(rate, length, dev):
    """[layer, position, neuron]: random tokens chosen as often as each neuron fires strongly, fixed for all problems."""
    gen = torch.Generator().manual_seed(901)
    p = torch.tensor(rate, dtype=torch.float32)
    return torch.stack([torch.rand(length, D_MLP, generator=gen) < p[l] for l in range(N_LAYERS)]).to(dev)


@torch.no_grad()
def solve(name, mlp_model, text, tok):
    f = OUT / f"{name}.jsonl"
    done = {r["id"]: r for r in read_jsonl(f)} if f.exists() else {}
    todo = sorted((i for i in text if i not in done), key=lambda i: len(text[i][0]))
    mlp_model.rule = RULES[name][1:]
    gold = problems()
    with open(f, "a") as out, tqdm(total=len(text), initial=len(done), desc=name, unit="problem") as bar:
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            x = tok([text[i][0] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(mlp_model.dev)
            stops = text[batch[0]][1]
            y = mlp_model.model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, max_new_tokens=MAX_NEW_TOKENS,
                                         do_sample=False, stop_strings=stops, tokenizer=tok, pad_token_id=tok.pad_token_id)
            for i, tokens in zip(batch, y[:, x.input_ids.shape[1]:]):
                answer = tok.decode(tokens[tokens != tok.pad_token_id], skip_special_tokens=True)
                answer = answer[:min([answer.find(s) for s in stops if s in answer], default=len(answer))]
                done[i] = {"id": i, "answer": answer, "correct": exact_match(answer, gold[i]["answer"])}
                out.write(json.dumps(done[i]) + "\n")
            out.flush()
            bar.update(len(batch))
            bar.set_postfix(acc=f"{np.mean([r['correct'] for r in done.values()]):.3f}")
    return {i: done[i]["correct"] for i in text}


ids = main_problem_ids()[:args.limit]
tok = load_tokenizer()
tok.padding_side = "left"
text = prompts(f"checkpoint_{BEFORE}", tok)
text = {i: text[i] for i in ids}
solutions = teacher.solutions(ids)
cut = cutoffs()
rate = strong_rate(cut, solutions)
longest = max(max(len(tok(t, add_special_tokens=False)["input_ids"]) + MAX_NEW_TOKENS for t, _ in text.values()),
              max(len(p) + len(a) for p, a in solutions.values())) + 8

for start in (BEFORE, AFTER):
    names = [n for n in args.rules if RULES[n][0] == start]
    if not names:
        continue
    m = TwoWeightMLPs(start, torch.float16, cut, None)
    m.random_tokens = random_table(rate, longest, m.dev)
    for name in names:
        correct = solve(name, m, text, tok)
        print(f"{name}: {100 * np.mean(list(correct.values())):.1f}%", flush=True)
        if not args.limit:
            update_table(RESULTS / "accuracy" / "strong_firings.csv", name, correct)
    del m
    free_gpu()

# how many contributions the rules replace on the updated model's solutions, with all MLP contributions swapped
m = TwoWeightMLPs(BEFORE, torch.float32, cut, None)
m.random_tokens = random_table(rate, longest, m.dev)
m.rule, m.replaced = ("all", False), {"strong": [], "random": []}
lengths = []
for prompt, answer in tqdm(list(solutions.values())[:N_CALIBRATION], desc="count replaced contributions", unit="problem"):
    m.answer = slice(len(prompt), None)
    lengths += [len(answer)] * N_LAYERS
    with torch.no_grad():
        m.model.model(input_ids=torch.tensor([prompt + answer], device=m.dev), use_cache=False)
replaced = {k: float(np.average(v, weights=lengths)) for k, v in m.replaced.items()}
(OUT / "replaced.json").write_text(json.dumps(replaced, indent=1))
print("share of contributions replaced:", replaced)
