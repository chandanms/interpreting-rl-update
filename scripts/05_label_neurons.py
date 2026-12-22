"""Describe each pole from its firings before RL, then test the description before and after RL (Section 2.1, Figure 1).

Uses an OpenAI-compatible API. Set OPENAI_API_KEY, and OPENAI_BASE_URL for another provider. The post used gpt-6.1-sol
at medium effort for both roles. The full run makes about 7,500 calls, so check the price first; --dry-run only writes
example prompts. It sends excerpts of GSM1k, the worked solutions and No Robots to the provider. Calls are cached.

    uv run --extra labels python scripts/05_label_neurons.py --dry-run
    uv run --extra labels python scripts/05_label_neurons.py --limit 5
    uv run --extra labels python scripts/05_label_neurons.py
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from rlupdate.checkpoints import load_tokenizer
from rlupdate.firings import load_poles, load_traces
from rlupdate.labels import BANDS, PoleTests, parse_choices, parse_label, summarise
from rlupdate.paths import DATA, RESULTS
from rlupdate.probe import load_probe, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt-6.1-sol")
ap.add_argument("--effort", default="medium")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--limit", type=int, help="only the first few poles; results go to a separate folder")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

out = RESULTS / ("labels_smoke" if args.limit or args.dry_run else "labels")
out.mkdir(parents=True, exist_ok=True)
probe = load_probe()
tests = PoleTests(probe, load_traces(probe), load_tokenizer())
poles = load_poles()[:1 if args.dry_run else args.limit]
prepared = {p["uid"]: tests.prepare(p) for p in tqdm(poles, desc="choose passages", unit="pole")}
partner = json.loads((DATA / "shuffled_labels.json").read_text())  # whose description each pole gets in the control

if args.dry_run:
    p = prepared[poles[0]["uid"]]
    blank = {k: f"<{k}>" for k in ("label", "description", "token_pattern")}
    prompts = {"label": tests.label_prompt(poles[0], p["examples"]),
               "detect": tests.detection_prompt(blank, p["tests"]["before_top0.1"])}
    (out / "example_prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False))
    raise SystemExit(f"wrote {out / 'example_prompts.json'}; nothing was sent")

from openai import OpenAI  # noqa: E402

client = OpenAI(max_retries=6, timeout=300)
calls = out / f"calls_{args.model.replace('/', '_')}.jsonl"
done = {r["key"]: r["answer"] for r in read_jsonl(calls)} if calls.exists() else {}
lock = threading.Lock()


def ask(job):
    key, prompt, parse = job
    for _ in range(3):
        r = client.chat.completions.create(model=args.model, messages=prompt(), reasoning_effort=args.effort,
                                           max_completion_tokens=16000)
        answer = parse(r.choices[0].message.content)
        if answer is not None:
            with lock, calls.open("a") as f:
                done[key] = answer
                f.write(json.dumps({"key": key, "answer": answer}) + "\n")
            return
    tqdm.write(f"{key}: no usable answer in 3 attempts")


def run(jobs, desc):
    jobs = [j for j in jobs if j[0] not in done]
    with ThreadPoolExecutor(args.workers) as pool:
        list(tqdm(pool.map(ask, jobs), total=len(jobs), desc=desc, unit="call"))


run([(f"label|{p['uid']}", lambda p=p: tests.label_prompt(p, prepared[p["uid"]]["examples"]), parse_label)
     for p in poles], "write descriptions")
labels = {p["uid"]: done[f"label|{p['uid']}"] for p in poles if f"label|{p['uid']}" in done}

jobs = []
for uid in labels:
    conditions = {c: (labels[uid], pairs) for c, pairs in prepared[uid]["tests"].items()}
    if partner[uid] in labels:
        conditions |= {f"shuffled_{b}": (labels[partner[uid]], prepared[uid]["tests"][f"before_{b}"]) for b in BANDS}
    jobs += [(f"detect|{uid}|{c}", uid, c, lab, pairs) for c, (lab, pairs) in conditions.items() if pairs]
run([(key, lambda lab=lab, pairs=pairs: tests.detection_prompt(lab, pairs),
      lambda text, n=len(pairs): parse_choices(text, n)) for key, _, _, lab, pairs in jobs], "detection test")

judged = {uid: {} for uid in labels}
for key, uid, c, _, pairs in jobs:
    if key in done:
        judged[uid][c] = [int(a == ("A" if p["fires_first"] else "B")) for a, p in zip(done[key], pairs)]
(out / "descriptions.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False))
(out / "judged.json").write_text(json.dumps(judged))
summary = summarise(judged, poles)
for c in ("before_top0.1", "after_top0.1", "shuffled_top0.1"):
    if c in summary["all"]:
        print(f"{c}: {100 * summary['all'][c]['mean']:.1f}%")
print("new firings:", summary["new_firings"])
