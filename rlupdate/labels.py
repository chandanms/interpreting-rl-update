"""Descriptions of poles and the detection test: examples, matched test passages, prompts and answer parsing."""
from __future__ import annotations

import json
import re
import zlib

import numpy as np

from .firings import MODELS, Traces
from .stats import mean_interval

# bands of firing strength, as percentiles of a pole's own strengths over the labelling half
BANDS = {"top0.1": "top 0.1%", "top1": "top 1%", "top3": "top 3%"}
N_EXAMPLES = {"top0.1": 15, "top1": 10, "top3": 10}
N_PAIRS = 10
CONTEXT_BEFORE, CONTEXT_AFTER = 120, 8
CONDITIONS = tuple(f"{m}_{b}" for b in BANDS for m in MODELS) + tuple(f"shuffled_{b}" for b in BANDS) + ("new",)


class PoleTests:
    """Chooses labelling examples from one half of the texts and test pairs from the other half."""

    def __init__(self, probe, traces: Traces, tok):
        self.probe, self.tr, self.tok = probe, traces, tok
        half = probe.alternating_halves(range(len(probe.ids)))
        in_label_half = np.array([half[int(r)] == 0 for r in traces.item])
        self.label_tokens, self.test_tokens = np.flatnonzero(in_label_half), np.flatnonzero(~in_label_half)
        change = np.flatnonzero(np.diff(traces.item)) + 1
        starts, ends = np.r_[0, change], np.r_[change, len(traces.item)] - 1
        self.first, self.last = np.repeat(starts, ends - starts + 1), np.repeat(ends, ends - starts + 1)

    def _distinct_items(self, candidates, rng, k, per_item=1):
        """k candidates in random order, at most per_item from one text."""
        out, used = [], {}
        for t in candidates[rng.permutation(len(candidates))]:
            r = int(self.tr.item[t])
            if used.get(r, 0) < per_item:
                out.append(int(t))
                used[r] = used.get(r, 0) + 1
                if len(out) == k:
                    break
        return out

    def thresholds(self, pole) -> dict:
        return {m: np.quantile(self.tr.strength(m, pole)[self.label_tokens], [.90, .97, .99, .999]) for m in MODELS}

    @staticmethod
    def _band_masks(x, q):
        return {"top3": (x >= q[1]) & (x < q[2]), "top1": (x >= q[2]) & (x < q[3]), "top0.1": x >= q[3]}

    def prepare(self, pole) -> dict:
        rng = np.random.default_rng(zlib.crc32(f"unit|{pole['uid']}".encode()))
        x = {m: self.tr.strength(m, pole) for m in MODELS}
        q = self.thresholds(pole)
        bands = {m: self._band_masks(x[m], q[m]) for m in MODELS}

        examples = []
        for b in BANDS:
            candidates = self.label_tokens[bands["before"][b][self.label_tokens]]
            examples += self._distinct_items(candidates, rng, N_EXAMPLES[b], per_item=2 if b == "top0.1" else 1)

        def quiet(t, m):
            """A passage in which the pole stays at or below its 90th percentile throughout."""
            lo, hi = max(self.first[t], t - CONTEXT_BEFORE), min(self.last[t], t + CONTEXT_AFTER)
            return x[m][lo:hi + 1].max() <= q[m][0]

        def pairs(firing, m, same_class):
            out = []
            test = self.test_tokens
            for t in self._distinct_items(test[firing[test]], rng, N_PAIRS):
                pool = test[(self.tr.item[test] != self.tr.item[t]) & (x[m][test] <= q[m][0])]
                if same_class:
                    pool = pool[self.tr.token_class[pool] == self.tr.token_class[t]]
                other = next((int(c) for c in pool[rng.permutation(len(pool))[:400]] if quiet(c, m)), None)
                if other is not None:
                    out.append({"fires": t, "quiet": other, "fires_first": bool(rng.random() < 0.5)})
            return out

        tests = {}
        for m in MODELS:
            for b in ("top3", "top1", "top0.1"):
                tests[f"{m}_{b}"] = pairs(bands[m][b], m, True)
                pairs(bands[m][b], m, False)  # unused; keeps the random draws the same as in the post
        tests["new"] = pairs((x["after"] >= q["after"][2]) & (x["before"] < q["before"][1]), "after", True)
        return {"examples": examples, "tests": tests}

    # -------------------------------------------------------------- text
    def excerpt(self, t: int, marks: dict[int, str] | None = None) -> str:
        """The text around token t with t in double brackets; marks add strength bands (labelling prompt only)."""
        row, p = int(self.tr.item[t]), int(self.tr.position[t])
        ids = self.probe.tokens(row)[0][0].tolist()
        start, end = max(0, p - CONTEXT_BEFORE), min(len(ids), p + CONTEXT_AFTER + 1)
        offset = t - p  # answers are contiguous, so trace index = position + offset
        out, run = [], []
        for j in range(start, end):
            band = (marks or {}).get(j + offset) if self.first[t] <= j + offset <= self.last[t] else None
            if j != p and band is None:
                run.append(ids[j])
                continue
            out.append(self.tok.decode(run) if run else "")
            run = []
            word = self.tok.decode([ids[j]])
            out.append((f"⟦{word}⟧" if j == p else f"«{word}»") + (f"{{{band}}}" if band else ""))
        out.append(self.tok.decode(run) if run else "")
        return ("…" if start > 0 else "") + "".join(out).replace("\n", "⏎") + ("…" if end < len(ids) else "")

    def label_prompt(self, pole, examples) -> list[dict]:
        x, q = self.tr.strength("before", pole), self.thresholds(pole)["before"]

        def band(t):
            return BANDS["top0.1" if x[t] >= q[3] else "top1" if x[t] >= q[2] else "top3"]
        blocks = []
        for i, t in enumerate(examples, 1):
            window = range(max(self.first[t], t - CONTEXT_BEFORE), min(self.last[t], t + CONTEXT_AFTER) + 1)
            blocks.append(f"[{i}] " + self.excerpt(t, {j: band(j) for j in window if j == t or x[j] >= q[1]}))
        a = N_EXAMPLES["top0.1"]
        b = a + N_EXAMPLES["top1"]
        return [{"role": "system", "content": LABEL_SYSTEM},
                {"role": "user", "content": LABEL_USER.format(note=NOTE, a=a, a1=a + 1, b=b, b1=b + 1, n=len(blocks),
                                                              excerpts="\n".join(blocks))}]

    def detection_prompt(self, label: dict, pairs: list[dict]) -> list[dict]:
        items = []
        for i, p in enumerate(pairs, 1):
            first, second = (p["fires"], p["quiet"]) if p["fires_first"] else (p["quiet"], p["fires"])
            items.append(f"Item {i}\nA: {self.excerpt(first)}\nB: {self.excerpt(second)}")
        return [{"role": "system", "content": DETECT_SYSTEM},
                {"role": "user", "content": DETECT_USER.format(**label, note=NOTE, items="\n".join(items))}]


NOTE = ("The texts are chat transcripts: '<|user|>' starts the user's message and '<|assistant|>' starts the "
        "reply. '⏎' is a line break and '…' means the excerpt was cut.")

LABEL_SYSTEM = ("You are an expert at interpreting neurons in language models. You write descriptions of a neuron that "
                "let another reader predict, from text alone, where the neuron fires.")

LABEL_USER = """Below are excerpts of text processed by a language model. {note} One neuron's activation is recorded at every token of the reply (not of the user's message).

In each excerpt, ⟦token⟧{{band}} marks the token the excerpt is centred on, with how strongly the neuron fires there, as a percentile band of all its activations in this text collection: {{top 0.1%}} (strongest), {{top 1%}} or {{top 3%}}. Other reply tokens where the neuron fires in one of these bands are marked «token»{{band}}. Unmarked reply tokens have weaker or zero activation. The activation at a token is computed from that token and everything before it, and often relates to what comes next.

Excerpts 1-{a} are centred on top-0.1% activations, excerpts {a1}-{b} on top-1% activations and excerpts {b1}-{n} on top-3% activations.

{excerpts}

Describe what makes this neuron fire, so that someone could tell from text alone whether it fires on a given token. Return JSON only:
{{"label": "<at most 10 words>", "description": "<1-3 sentences: what context or meaning makes it fire, and what makes it fire more strongly>", "token_pattern": "<1 sentence: which tokens it fires on>"}}"""

DETECT_SYSTEM = "You predict where a language-model neuron fires, using only a written description of the neuron."

DETECT_USER = """Neuron description
Label: {label}
Description: {description}
Token pattern: {token_pattern}

{note} Each item below has two excerpts, A and B, and in each excerpt one token is marked ⟦like this⟧. In exactly one of the two excerpts the neuron fires strongly on the marked token; in the other it does not.

For each item, say which excerpt (A or B) has the neuron firing on its marked token, and your confidence from 50 (a guess) to 100 (certain), written as an integer in digits.

{items}

Return JSON only: {{"answers": [{{"item": 1, "choice": "A", "confidence": 80}}, ...]}} with exactly one entry per item."""


# ------------------------------------------------------------------ answers
def _json(text: str):
    # the judge sometimes spells out its confidence, which is not used
    text = re.sub(r'("confidence"\s*:\s*)"?[A-Za-z][A-Za-z\- ]*"?(?=\s*[,}])', r"\g<1>50", text or "")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def parse_label(text):
    d = _json(text)
    keys = ("label", "description", "token_pattern")
    ok = isinstance(d, dict) and all(isinstance(d.get(k), str) and d[k].strip() for k in keys)
    return {k: d[k] for k in keys} if ok else None


def parse_choices(text, n: int):
    """The n choices in item order, or None if any is missing."""
    d = _json(text)
    got = {}
    for a in (d.get("answers") if isinstance(d, dict) and isinstance(d.get("answers"), list) else []):
        try:
            got[int(a["item"])] = str(a["choice"]).strip().upper()
        except (KeyError, TypeError, ValueError):
            continue
    choices = [got.get(i) for i in range(1, n + 1)]
    return choices if all(c in ("A", "B") for c in choices) else None


# ------------------------------------------------------------------ summary
def summarise(judged: dict[str, dict[str, list[int]]], poles: list[dict]) -> dict:
    """judged[pole][condition] = 0/1 per pair. Means over poles, and pooled pairs for the few new firings."""
    groups = {"all": judged, **{g: {p["uid"]: judged[p["uid"]] for p in poles if g in p["groups"] and p["uid"] in judged}
                                for g in ("random", "changed")}}
    out = {g: {c: mean_interval([np.mean(j[c]) for j in js.values() if j.get(c)]) for c in CONDITIONS
               if any(j.get(c) for j in js.values())} for g, js in groups.items()}
    change = {p["uid"]: p.get("relative_change") or 0 for p in poles}

    def pooled(keep):
        v = [x for u, j in judged.items() if keep(u) for x in j.get("new", [])]
        return {"accuracy": float(np.mean(v)), "n": len(v)} if v else None
    out["new_firings"] = {"all": pooled(lambda u: True), "more_active": pooled(lambda u: change[u] > 0),
                          "less_active": pooled(lambda u: change[u] < 0)}
    return out
