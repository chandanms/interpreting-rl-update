"""How much each firing matters: the change in the next-token distribution when it is set to zero (Section 2.2, Table 2).

For each of the 685 poles, 30 texts (its 20 strongest and 10 random). One forward pass caches the residual stream; the
ablated passes restart from the pole's layer. GPU, about 2 hours per checkpoint on a T4; finished texts are skipped.

    uv run python scripts/06_firing_damage.py [--limit 2]
"""
import argparse
import csv
import json
import zlib

import numpy as np
import torch
from tqdm import tqdm
from transformers.masking_utils import create_causal_mask

from rlupdate.activations import open_stats
from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, SFT, free_gpu, load_model, mlps, set_determinism
from rlupdate.firings import TRACES, columns_on_disk, load_poles
from rlupdate.paths import RESULTS
from rlupdate.probe import load_probe
from rlupdate.stats import mean_interval

N_TOP, N_RANDOM, N_BINS = 20, 10, 10
MAX_BATCH_TOKENS = 8192
OUT = RESULTS / "firing_damage"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="smoke test: only the first few texts, no analysis")
args = ap.parse_args()
set_determinism()
probe, poles, column = load_probe(), load_poles(), columns_on_disk()
sign = np.array([1.0 if p["pole"] == "pos" else -1.0 for p in poles], np.float32)
col = np.array([column[p["layer"], p["neuron"]] for p in poles])


def choose_texts() -> list[dict[str, list[str]]]:
    peak = np.stack([np.maximum(*[np.clip(z[m][:, col].astype(np.float32) * sign, 0, None).max(0)
                                  for m in ("before", "after")])
                     for z in (np.load(TRACES / f"{i}.npz") for i in tqdm(probe.ids, desc="choose texts"))])
    out = []
    for j, p in enumerate(poles):
        top = np.argsort(-peak[:, j], kind="stable")[:N_TOP]
        rest = np.setdiff1d(np.arange(len(peak)), top)
        rand = np.random.default_rng(zlib.crc32(p["uid"].encode())).choice(rest, N_RANDOM, replace=False)
        out.append({"top": [probe.ids[i] for i in top], "random": [probe.ids[i] for i in rand]})
    return out


class Ablator:
    """Runs one text with single poles silenced, one pole per batch row, next to an intact row."""

    def __init__(self, model):
        self.model, self.core, self.ablate, self.activation = model, model.model, None, {}
        for l, mlp in enumerate(mlps(model)):
            mlp.down_proj.register_forward_pre_hook(self._hook(l))

    def _hook(self, l):
        def hook(module, args):
            a = args[0]
            if self.ablate is None:
                self.activation[l] = a[0]
            elif self.ablate[0] == l:
                _, neuron, sgn = self.ablate
                a, row = a.clone(), torch.arange(len(neuron), device=a.device)
                v = a[row, :, neuron]
                a[row, :, neuron] = torch.where(sgn[:, None] * v > 0, torch.zeros_like(v), v)
                return (a,)
        return hook

    @torch.no_grad()
    def read(self, ids):
        self.ablate = None
        h = self.core.embed_tokens(ids)
        position = torch.arange(ids.shape[1], device=ids.device)[None]
        self.kwargs = {"attention_mask": create_causal_mask(config=self.core.config, inputs_embeds=h, attention_mask=None,
                                                            past_key_values=None, position_ids=position),
                       "position_embeddings": self.core.rotary_emb(h, position_ids=position), "position_ids": position}
        self.residual = []
        for layer in self.core.layers:
            self.residual.append(h)
            h = layer(h, **self.kwargs)

    @torch.no_grad()
    def damage(self, layer, neurons, signs, mask) -> np.ndarray:
        """KL(intact || ablated) at every answer token, [poles, tokens]. The last batch row is left intact."""
        dev = mask.device
        self.ablate = (layer, torch.tensor([*neurons, 0], device=dev), torch.tensor([*signs, 0.0], device=dev))
        h = self.residual[layer].expand(len(neurons) + 1, -1, -1).contiguous()
        for block in self.core.layers[layer:]:
            h = block(h, **self.kwargs)
        self.ablate = None
        logp = [torch.log_softmax(self.model.lm_head(x[mask]).double(), -1) for x in self.core.norm(h)]
        return torch.stack([(logp[-1].exp() * (logp[-1] - q)).sum(-1) for q in logp[:-1]]).float().cpu().numpy()


def measure(texts):
    readers = {}
    for j, t in enumerate(texts):
        for i in t["top"] + t["random"]:
            readers.setdefault(i, []).append(j)
    items = [i for i in probe.ids if i in readers][:args.limit]
    for label, name in (("before", BEFORE), ("after", AFTER)):
        out = OUT / "tokens" / label
        out.mkdir(parents=True, exist_ok=True)
        todo = [i for i in items if not (out / f"{i}.npz").exists()]
        if not todo:
            continue
        ablator = Ablator(load_model(name))
        dev = next(ablator.model.parameters()).device
        for item in tqdm(todo, desc=label, unit="text"):
            ids, mask = probe.tokens(probe.ids.index(item), dev)
            end = int(torch.nonzero(mask).max()) + 1
            ids, mask = ids[:, :end], mask[:end]
            ablator.read(ids)
            damage, activation = {}, {}
            size = max(1, MAX_BATCH_TOKENS // end - 1)
            for l in sorted({poles[j]["layer"] for j in readers[item]}):
                here = [j for j in readers[item] if poles[j]["layer"] == l]
                for j in here:
                    activation[j] = ablator.activation[l][mask, poles[j]["neuron"]].cpu().numpy()
                for b in range(0, len(here), size):
                    batch = here[b:b + size]
                    damage |= dict(zip(batch, ablator.damage(l, [poles[j]["neuron"] for j in batch],
                                                             [float(sign[j]) for j in batch], mask)))
            order = sorted(damage)
            np.savez(out / f"{item}.npz", poles=order, position=torch.nonzero(mask).flatten().cpu().numpy(),
                     damage=np.stack([damage[j] for j in order]), activation=np.stack([activation[j] for j in order]))
        del ablator
        free_gpu()


# ------------------------------------------------------------------ analysis
def spearman(a, b):
    """Rank correlation down each column; ties are broken by order (peak activations are continuous)."""
    ra, rb = (np.argsort(np.argsort(x, axis=0), axis=0).astype(float) for x in (a, b))
    ra, rb = ra - ra.mean(0), rb - rb.mean(0)
    return (ra * rb).sum(0) / np.sqrt((ra ** 2).sum(0) * (rb ** 2).sum(0))


def location():
    """Do the same texts make a pole fire hardest? Rank correlation of its peak firing per text."""
    out = {"before_vs_after": [], "sft_vs_before": [], "random_neuron": []}
    rng = np.random.default_rng(0)
    groups = {}
    for p in poles:
        groups.setdefault((p["layer"], p["pole"]), []).append(p["neuron"])
    for (l, pole), neurons in sorted(groups.items()):
        x = {m: np.asarray(open_stats(m, (f"{pole}_max",), probe)[f"{pole}_max"][:, l], float) for m in (SFT, BEFORE, AFTER)}
        other = [rng.choice(np.setdiff1d(np.arange(D_MLP), [n])) for n in neurons]
        out["before_vs_after"] += spearman(x[BEFORE][:, neurons], x[AFTER][:, neurons]).tolist()
        out["sft_vs_before"] += spearman(x[SFT][:, neurons], x[BEFORE][:, neurons]).tolist()
        out["random_neuron"] += spearman(x[BEFORE][:, neurons], x[AFTER][:, other]).tolist()
    return {k: mean_interval(v) for k, v in out.items()}


def collect(texts):
    """Every firing: pole, model (0 before, 1 after), strength (1 = the pole's strongest before RL), damage, gate, text."""
    parts = {k: [] for k in ("pole", "model", "strength", "damage", "gate_open", "item", "position")}
    for row, item in enumerate(tqdm(probe.ids, desc="collect firings")):
        if not (OUT / "tokens" / "before" / f"{item}.npz").exists():
            continue
        trace = np.load(TRACES / f"{item}.npz")
        for m, label in enumerate(("before", "after")):
            z = np.load(OUT / "tokens" / label / f"{item}.npz")
            gate = trace[f"gate_{label}"]
            damage, activation = z["damage"], z["activation"]
            for r, j in enumerate(z["poles"]):
                s = activation[r] * sign[j]
                on = s > 0
                n = int(on.sum())
                for k, v in (("pole", np.full(n, j)), ("model", np.full(n, m)), ("strength", s[on]), ("damage", damage[r][on]),
                             ("gate_open", gate[on, col[j]] > 0), ("item", np.full(n, row)), ("position", z["position"][on])):
                    parts[k].append(v)
    f = {k: np.concatenate(v) for k, v in parts.items()}
    scale = np.zeros(len(poles))
    np.maximum.at(scale, f["pole"][f["model"] == 0], f["strength"][f["model"] == 0])
    f["strength"] = (f["strength"] / scale[f["pole"]]).astype(np.float32)
    np.savez_compressed(OUT / "firings.npz", **f, scale=scale)
    return f


def average_ranks(x):
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count + 1) / 2)[inverse]


def compare_damage(f, texts):
    """Per pole: is damage related to firing strength in the same way before and after? The reference compares two
    halves of the pole's texts within the model before RL."""
    order = np.argsort(f["pole"], kind="stable")
    bounds = np.searchsorted(f["pole"][order], np.arange(len(poles) + 1))
    rows = []
    for j, p in enumerate(tqdm(poles, desc="compare damage")):
        d = {k: v[order[bounds[j]:bounds[j + 1]]] for k, v in f.items()}
        rng = np.random.default_rng(zlib.crc32(f"half{p['uid']}".encode()))
        half = [*rng.permutation(texts[j]["top"])[:N_TOP // 2], *rng.permutation(texts[j]["random"])[:N_RANDOM // 2]]
        in_a = np.isin(d["item"], [probe.ids.index(i) for i in half])
        edges = np.quantile(d["strength"][d["model"] == 0], np.linspace(0, 1, N_BINS + 1))
        bins = np.clip(np.searchsorted(edges[1:-1], d["strength"], side="right"), 0, N_BINS - 1)

        def profile(keep):
            return np.array([d["damage"][keep & (bins == b)].astype(float).mean() if (keep & (bins == b)).sum() >= 3 else np.nan
                             for b in range(N_BINS)])

        def correlation(a, b):
            ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.sum() < 5:
                return np.nan
            ra, rb = average_ranks(a[ok]), average_ranks(b[ok])
            return np.corrcoef(ra, rb)[0, 1] if ra.std() and rb.std() else np.nan

        def fold(a, b):
            return np.log2(d["damage"][a].astype(float).sum() / d["damage"][b].astype(float).sum())

        before, after = d["model"] == 0, d["model"] == 1
        open_ = d["gate_open"]
        rows.append({
            "uid": p["uid"], "profile_before_vs_after": correlation(profile(before & in_a), profile(after & in_a)),
            "profile_reference": correlation(profile(before & in_a), profile(before & ~in_a)),
            "log2_total_before_vs_after": fold(after & in_a, before & in_a),
            "log2_total_reference": fold(before & in_a, before & ~in_a),
            "profile_all_texts": correlation(profile(before), profile(after)), "log2_total_all_texts": fold(after, before),
            **{f"open_share_{m}": d["damage"][k & open_].astype(float).sum() / d["damage"][k].astype(float).sum()
               for m, k in (("before", before), ("after", after))}})
    with open(OUT / "per_pole.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    column_of = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    return {"profile": {k: mean_interval(column_of(f"profile_{k}")) for k in ("before_vs_after", "reference")},
            "abs_log2_total": {k: mean_interval(np.abs(column_of(f"log2_total_{k}"))) for k in ("before_vs_after", "reference")}}


if __name__ == "__main__":
    texts = choose_texts()
    measure(texts)
    if not args.limit:
        summary = {"n_poles": len(poles), "location": location(), **compare_damage(collect(texts), texts)}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
