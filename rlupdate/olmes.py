"""Greedy GSM1k accuracy with OLMES (8-shot chat, the gsm8k::tulu settings) and vLLM, run from its own environment."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .paths import EVAL_ENV, RESULTS
from .probe import GSM1K_CLEAN, read_jsonl

BIN = EVAL_ENV / ".venv" / "bin"
RUNS = RESULTS / "olmes"
ATTENTION = os.environ.get("RLUPDATE_VLLM_ATTENTION", "TRITON_ATTN")  # the backend used for every number in the post


def problems() -> dict[str, dict]:
    """Cleaned GSM1k (1,146 problems), by id and in file order."""
    if not GSM1K_CLEAN.exists():
        raise SystemExit("GSM1k has not been prepared yet. Run scripts/01_build_probe_set.py first.")
    return {r["id"]: r for r in read_jsonl(GSM1K_CLEAN)}


def _task(run: Path, ids: list[str]) -> Path:
    gsm = problems()
    data = run / "data"
    data.mkdir(parents=True)
    with open(data / "test.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps({"question": gsm[i]["question"], "answer": str(gsm[i]["answer"])}) + "\n")
    task = run / "task.jsonl"
    task.write_text(json.dumps({
        "task_name": "gsm8k", "split": "test", "dataset_path": str(data), "dataset_name": None,
        "primary_metric": "exact_match", "use_chat_format": True, "num_shots": 8, "fewshot_source": "STD:GSM8k",
        "random_subsample_seed": 42, "chat_overrides": {"context_kwargs": {"fewshot_as_multiturn": True}},
        "metadata": {"alias": "gsm1k::tulu", "regimes": ["Tulu"]}}) + "\n")
    return task


def _run(cmd: list[str], env: dict, log_path: Path) -> int:
    """Run OLMES, showing and logging its output. vLLM can keep the process alive after a crash or after the final
    metrics are written, so it is stopped if the output goes quiet at either point."""
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    state = {"last": time.time(), "tail": b""}

    def pump():
        with open(log_path, "wb") as log:
            while chunk := os.read(proc.stdout.fileno(), 65536):
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
                state["last"], state["tail"] = time.time(), (state["tail"] + chunk)[-20000:]

    def stop():
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            time.sleep(2)
            quiet = time.time() - state["last"]
            crashed = b"Traceback (most recent call last)" in state["tail"]
            if crashed and quiet > 90:
                stop()
                return 1
            if not crashed and b"Saving beaker metrics.json" in state["tail"] and quiet > 60:
                stop()
                return 0
    except KeyboardInterrupt:
        stop()
        raise
    reader.join(10)
    return proc.returncode


def _rows(run: Path, kind: str) -> list[dict]:
    return read_jsonl(next(run.glob(f"task-000-*-{kind}.jsonl")))


def evaluate(name: str, model_dir: Path, ids: list[str]) -> dict[str, float]:
    """Problem id -> 0/1. Finished runs are reused."""
    if not (BIN / "olmes").exists():
        raise SystemExit("The evaluation environment is missing; see 'Setup' in README.md.")
    run = RUNS / name
    if not (run / "DONE").exists():
        shutil.rmtree(run, ignore_errors=True)
        run.mkdir(parents=True)
        task = _task(run, ids)
        env = {**os.environ, "PATH": f"{BIN}:{os.environ['PATH']}", "PYTHONUNBUFFERED": "1",
               "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_ATTENTION_BACKEND": ATTENTION,
               "PYTHONPATH": os.pathsep.join(filter(None, [str(EVAL_ENV / "shim"), os.environ.get("PYTHONPATH")]))}
        model_args = {"model_path": str(model_dir), "trust_remote_code": False, "dtype": "float16",
                      "max_length": 4096, "gpu_memory_utilization": 0.9}
        code = _run([str(BIN / "olmes"), "--model", name, "--model-type", "vllm", "--model-args",
                     json.dumps(model_args), "--task", str(task), "--output-dir", str(run), "--batch-size", "auto"],
                    env, run / "olmes.log")
        if code:
            raise SystemExit(f"{name}: OLMES failed; see {run / 'olmes.log'}")
        (run / "ids.json").write_text(json.dumps(ids))
        (run / "DONE").touch()
    order = json.loads((run / "ids.json").read_text())
    if order != list(ids):
        raise SystemExit(f"{run} holds a run on different problems; delete it to run again")
    return {order[int(p["native_id"])]: float(p["metrics"]["exact_match"]) for p in _rows(run, "predictions")}


def answers(name: str) -> dict[str, str]:
    """Problem id -> the text a model generated."""
    run = RUNS / name
    order = json.loads((run / "ids.json").read_text())
    return {order[int(p["native_id"])]: p["model_output"][0]["continuation"] for p in _rows(run, "predictions")}


def prompts(name: str, tok) -> dict[str, tuple[str, list[str]]]:
    """Problem id -> (rendered 8-shot prompt, stop strings), rebuilt from OLMES's saved requests."""
    run = RUNS / name
    order = json.loads((run / "ids.json").read_text())

    def render(c):
        return tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True) + c["assistant_prefix"]

    requests = {int(r["native_id"]): r["request"] for r in _rows(run, "requests")}
    recorded = _rows(run, "recorded-inputs")[0]
    if render(requests[int(recorded["native_id"])]["context"]) != recorded["requests"][0]["request"]["context"]:
        raise RuntimeError("the rebuilt prompt differs from the one OLMES used")
    return {order[k]: (render(r["context"]), r["stop_sequences"]) for k, r in requests.items()}


# ------------------------------------------------------------------ the scorer, for text generated outside OLMES
def exact_match(text: str, gold) -> float:
    """OLMES's gsm8k metric: the last number in the answer equals the reference."""
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", re.sub(r"(\d),(\d)", r"\1\2", text))

    def norm(s):
        for pattern in (",", "\\$", "(?s).*#### ", "\\.$"):
            s = re.sub(pattern, "", s)
        return s.lower()
    return float(norm(numbers[-1] if numbers else text) == norm(str(gold)))
