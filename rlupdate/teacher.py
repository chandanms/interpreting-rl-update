"""The model after RL as a teacher: its own solutions and its next-token distributions along them."""
from __future__ import annotations

import torch
from tqdm import tqdm

from .checkpoints import AFTER, free_gpu, load_model, load_tokenizer
from .olmes import answers, prompts
from .paths import RESULTS
from .probe import main_problem_ids

TOP = 64
FILE = RESULTS / "neuron_masks" / "teacher.pt"


def answer_logits(model, prompt: list[int], answer: list[int]) -> torch.Tensor:
    """Logits at the positions that predict the answer's tokens."""
    ids = torch.tensor([prompt + answer], device=next(model.parameters()).device)
    return model.lm_head(model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prompt) - 1:-1]).float()


def solutions(ids=None) -> dict[str, tuple[list[int], list[int]]]:
    """Problem id -> tokens of the 8-shot prompt and of the solution the model after RL wrote (script 02)."""
    tok, run = load_tokenizer(), f"checkpoint_{AFTER}"
    text, answer = prompts(run, tok), answers(run)
    return {i: (tok(text[i][0], add_special_tokens=False)["input_ids"], tok(answer[i], add_special_tokens=False)["input_ids"])
            for i in (ids or main_problem_ids())}


@torch.no_grad()
def distributions(ids=None) -> dict[str, dict]:
    """The teacher's 64 most likely next tokens at every step of its solutions, cached for the full set."""
    if ids is None and FILE.exists():
        return torch.load(FILE)
    model, out = load_model(AFTER), {}
    for i, (prompt, answer) in tqdm(solutions(ids).items(), desc="teacher", unit="problem"):
        logp, index = torch.log_softmax(answer_logits(model, prompt, answer), -1).topk(TOP, -1)
        out[i] = {"prompt": prompt, "answer": answer, "logp": logp.cpu(), "index": index.int().cpu()}
    del model
    free_gpu()
    if ids is None:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, FILE)
    return out


def kl(logits: torch.Tensor, t: dict) -> torch.Tensor:
    """Mean KL(teacher || model), over the teacher's top tokens plus one bucket for all the others."""
    logp, index = t["logp"].to(logits.device), t["index"].to(logits.device).long()
    logq = torch.log_softmax(logits, -1).gather(1, index)
    p = logp.exp()
    p_rest = (1 - p.sum(1)).clamp_min(1e-12)
    q_rest = (1 - logq.exp().sum(1)).clamp_min(1e-12)
    return ((p * (logp - logq)).sum(1) + p_rest * (p_rest.log() - q_rest.log())).mean()
