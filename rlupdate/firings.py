"""Token-level activations of the 685 studied poles, and what kind of token each firing is on."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from .paths import DATA, RESULTS

TRACES = RESULTS / "traces"
POLES = DATA / "poles.json"
MODELS = ("before", "after")

CLASSES = ["word", "eq", "op", "pre_operand", "num_operand", "pre_result", "num_result", "step_end", "punct_other",
           "ans_phrase", "pre_answer", "num_answer", "eos", "c_word", "c_num", "c_punct", "c_space", "c_eos"]
OPERATORS = {"+", "-", "*", "/", "×", "−", "÷"}
NUMBER = re.compile(r"^\d[\d,]*$")


def load_poles() -> list[dict]:
    """The studied poles: uid, layer, neuron, pole ("pos" or "neg"), groups and relative change.

    "random": 12 neurons per layer drawn at random, both poles. "changed": poles whose mean activation on the worked
    solutions changed by more than 25% (and is above the 20th percentile before RL). "example": the layer 14 neurons
    discussed in the post. Poles without enough distinct strong firings, and those used to pilot the prompts, are out.
    """
    return json.loads(POLES.read_text())


def neuron_columns(poles) -> list[tuple[int, int]]:
    return sorted({(p["layer"], p["neuron"]) for p in poles})


def classify(tokens: list[str], maths: bool) -> list[str]:
    """The role of each answer token, so that test passages can be matched by token type."""
    n, text = len(tokens), [t.strip() for t in tokens]
    if not maths:
        return ["c_eos" if "<|endoftext|>" in t else "c_space" if s == "" else
                "c_num" if any(ch.isdigit() for ch in s) else
                "c_punct" if not any(ch.isalnum() for ch in s) else "c_word" for t, s in zip(tokens, text)]
    number = [bool(NUMBER.match(s)) for s in text]
    for i in range(1, n - 1):  # a point or comma between two number tokens belongs to the number
        if (text[i] in {".", ","} and tokens[i] == text[i] and number[i - 1] and NUMBER.match(text[i + 1] or "x")
                and tokens[i + 1] == text[i + 1]):
            number[i] = True
    lower = [s.lower() for s in text]
    answer = next((i for i in range(n - 3, -1, -1) if lower[i:i + 4] == ["so", "the", "answer", "is"]), None)
    out, previous, role = [], None, None
    for i, (t, s) in enumerate(zip(tokens, text)):
        in_answer = answer is not None and i >= answer
        if "<|endoftext|>" in t:
            out.append("eos")
            continue
        if in_answer and i < answer + 4:
            out.append("ans_phrase")
        elif s == "" and i + 1 < n and number[i + 1]:
            out.append("pre_answer" if in_answer else "pre_result" if previous == "=" else "pre_operand")
        elif number[i]:
            if i == 0 or not number[i - 1]:
                role = "num_answer" if in_answer else "num_result" if previous == "=" else "num_operand"
            out.append(role)
        elif s == "=":
            out.append("eq")
        elif s in OPERATORS:
            out.append("op")
        elif s == ".":
            out.append("step_end")
        elif not any(ch.isalnum() for ch in s):
            out.append("punct_other")
        else:
            out.append("word")
        if s:
            previous = s
    return out


@dataclass
class Traces:
    """Every answer token of the main split, items one after another."""
    item: np.ndarray        # probe row of each token
    position: np.ndarray    # position in the item's token sequence
    token_class: np.ndarray
    activation: dict        # "before" / "after" -> fp16 [tokens, neurons]
    column: dict            # (layer, neuron) -> column

    def strength(self, model: str, pole: dict) -> np.ndarray:
        """How strongly the pole fires on each token (0 where the activation has the other sign)."""
        a = self.activation[model][:, self.column[(pole["layer"], pole["neuron"])]].astype(np.float32)
        return np.clip(a if pole["pole"] == "pos" else -a, 0, None)


def columns_on_disk() -> dict:
    f = TRACES / "columns.json"
    if not f.exists():
        raise SystemExit("No traces found. Run scripts/04_trace_firings.py first.")
    return {tuple(c): j for j, c in enumerate(json.loads(f.read_text()))}


def load_traces(probe) -> Traces:
    column = columns_on_disk()
    parts = {k: [] for k in ("position", "token_class", "before", "after")}
    items = []
    for row, i in enumerate(probe.ids):
        z = np.load(TRACES / f"{i}.npz")
        for k in parts:
            parts[k].append(z[k])
        items.append(np.full(len(z["position"]), row))
    parts = {k: np.concatenate(v) for k, v in parts.items()}
    return Traces(np.concatenate(items), parts["position"], parts["token_class"],
                  {m: parts[m] for m in MODELS}, column)
