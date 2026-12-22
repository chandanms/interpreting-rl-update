"""The probe set: GSM1k problems with worked solutions, and No Robots answers as a non-maths control.

Every checkpoint reads the same tokens. The post uses the main split only, so only that split is built; the
held-out rows are listed in the manifest and nothing here reads them.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from .checkpoints import AFTER, BEFORE
from .paths import DATA, RESULTS

MANIFEST = DATA / "probe_manifest.jsonl"     # which dataset rows, split and token hash (shipped)
SOLUTIONS = DATA / "gsm1k_solutions.jsonl"   # worked solutions (not shipped, see README.md)
PROBE = DATA / "generated" / "probe_set.jsonl"        # with the text (built by 01)
TOKENS = DATA / "generated" / "tokens.pt"
GSM1K_CLEAN = DATA / "generated" / "gsm1k_clean.jsonl"


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest() -> list[dict]:
    return read_jsonl(MANIFEST)


def token_hash(ids, mask) -> str:
    return hashlib.sha256(json.dumps([list(map(int, ids)), list(map(int, mask))]).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ tokenisation
def tokenize_chat(tok, user: str, assistant: str) -> tuple[list[int], list[bool]]:
    """Token ids of a one-turn chat and a mask of the tokens that lie entirely inside the assistant's text."""
    turn = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(turn + [{"role": "assistant", "content": assistant}], tokenize=False)
    prefix = tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
    if not text.startswith(prefix + assistant):
        raise ValueError("the chat template does not render the assistant text verbatim")
    start, end = len(prefix), len(prefix) + len(assistant)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [e > s and s >= start and e <= end for s, e in enc["offset_mapping"]]


def truncate_answer(tok, user: str, assistant: str, n_tokens: int) -> str:
    """Longest prefix of the answer, cut at a token boundary, with at most n_tokens tokens in context."""
    turn = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(turn + [{"role": "assistant", "content": assistant}], tokenize=False)
    start = len(tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=True))
    _, mask = tokenize_chat(tok, user, assistant)
    if sum(mask) <= n_tokens:
        return assistant
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    ends = [e - start for (_, e), m in zip(offsets, mask) if m]
    for k in range(n_tokens, 0, -1):  # a prefix can tokenise differently at the cut, so step back if needed
        cut = assistant[:ends[k - 1]]
        if sum(tokenize_chat(tok, user, cut)[1]) <= n_tokens:
            return cut
    raise RuntimeError("could not truncate the answer")


# ------------------------------------------------------------------ the built set
@dataclass
class ProbeSet:
    items: list[dict]

    @cached_property
    def ids(self) -> list[str]:
        return [r["id"] for r in self.items]

    @cached_property
    def is_maths(self) -> np.ndarray:
        return np.array([r["set"] == "reasoning" for r in self.items])

    def rows(self, limit: int | None = None) -> np.ndarray:
        """All rows, or with a limit a few from each of the two sets (for smoke tests)."""
        maths, control = np.flatnonzero(self.is_maths), np.flatnonzero(~self.is_maths)
        if limit:
            maths, control = maths[:(limit + 1) // 2], control[:limit // 2]
        return np.sort(np.concatenate([maths, control]))

    def alternating_halves(self, rows) -> dict[int, int]:
        """Row -> 0 or 1, alternating within each set."""
        rows = np.asarray(rows)
        return {int(r): j % 2 for s in (True, False) for j, r in enumerate(rows[self.is_maths[rows] == s])}

    @cached_property
    def _tokens(self) -> dict:
        t = torch.load(TOKENS)
        if t["ids"] != self.ids:
            raise RuntimeError("tokens.pt and probe_set.jsonl differ; rerun scripts/01_build_probe_set.py")
        return t

    def tokens(self, row: int, dev="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """(input ids [1, S], assistant mask [S])."""
        return self._tokens["input_ids"][row].to(dev)[None], self._tokens["mask"][row].to(dev)


def load_probe() -> ProbeSet:
    if not PROBE.exists():
        raise SystemExit("The probe set has not been built yet. Run scripts/01_build_probe_set.py first.")
    return ProbeSet(read_jsonl(PROBE))


# ------------------------------------------------------------------ accuracy items
def main_problem_ids() -> list[str]:
    """The 743 main-split GSM1k problems used for every accuracy."""
    return [r["id"] for r in manifest() if r["set"] == "reasoning" and r["split"] == "main"]


def read_table(path) -> tuple[list[str], dict[str, np.ndarray]]:
    """A per-problem table: problem ids and one 0/1 column per model."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    return ids, {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0] if k != "id"}


def update_table(path, column: str, correct: dict[str, float]) -> None:
    """Add or replace one model's column in a per-problem table."""
    ids = main_problem_ids()
    cols = {}
    if path.exists():
        old_ids, cols = read_table(path)
        if old_ids != ids:
            raise RuntimeError(f"{path} lists different problems")
    cols[column] = np.array([correct[i] for i in ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", *cols])
        for j, i in enumerate(ids):
            w.writerow([i, *("" if np.isnan(c[j]) else int(c[j]) for c in cols.values())])


def crossfit_halves() -> dict[str, list[str]]:
    """Halves A and B of the main problems, stratified by whether each checkpoint solved the problem.
    A neuron mask learned on one half is scored on the other."""
    ids, acc = read_table(RESULTS / "accuracy" / "checkpoints.csv")
    before, after = acc[BEFORE], acc[AFTER]
    rng = np.random.default_rng(0)
    half = np.zeros(len(ids), int)
    for a in (0, 1):
        for b in (0, 1):
            idx = rng.permutation(np.flatnonzero((before == a) & (after == b)))
            half[idx[len(idx) // 2:]] = 1
    return {h: [i for i, x in zip(ids, half) if x == k] for k, h in enumerate("AB")}
