"""Download GSM1k and No Robots at pinned commits and rebuild the exact token sequences used in the post.

The datasets are not redistributed here. data/probe_manifest.jsonl lists the rows used and a hash of each item's
tokens, which this script checks. The worked solutions are not shipped either (see README.md); without them only the
cleaned GSM1k problems are written, which is all that scripts 02, 09 and 11 need. CPU, a few minutes.

    uv run python scripts/01_build_probe_set.py
"""
import argparse
import csv
import json

import torch
from datasets import load_dataset
from tqdm import tqdm

from rlupdate.checkpoints import load_tokenizer
from rlupdate.paths import DATA
from rlupdate.probe import (GSM1K_CLEAN, PROBE, SOLUTIONS, TOKENS, manifest, read_jsonl, token_hash, tokenize_chat,
                            truncate_answer)

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
sources = json.loads((DATA / "sources.json").read_text())
gsm = load_dataset(sources["gsm1k"]["repo"], split="test", revision=sources["gsm1k"]["commit"])
control = load_dataset(sources["no_robots"]["repo"], split="test", revision=sources["no_robots"]["commit"])
tok = load_tokenizer()
PROBE.parent.mkdir(parents=True, exist_ok=True)

with open(DATA / "gsm1k_removed.csv", newline="") as f:
    removed = {r["id"] for r in csv.DictReader(f)}
with open(GSM1K_CLEAN, "w") as f:
    rows = [{"id": f"gsm1k_{i:04d}", "question": r["question"], "answer": r["answer"]} for i, r in enumerate(gsm)]
    kept = [r for r in rows if r["id"] not in removed]
    f.writelines(json.dumps(r) + "\n" for r in kept)
print(f"GSM1k: {len(rows)} problems, {len(kept)} after removing published and contaminated ones")

if not SOLUTIONS.exists():
    print(f"{SOLUTIONS} is missing, so the texts for the activation experiments were not built (see README.md)")
    raise SystemExit(0)
solutions = {r["id"]: r["solution"] for r in read_jsonl(SOLUTIONS)}
items, ids, masks, wrong = [], [], [], []
for m in tqdm([m for m in manifest() if m["split"] == "main"], desc="tokenise", unit="item"):
    if m["set"] == "reasoning":
        user, answer = gsm[m["source_idx"]]["question"], solutions[m["id"]]
    else:  # No Robots answers are cut so that their lengths match the GSM1k solutions
        user, answer = (t["content"] for t in control[m["source_idx"]]["messages"])
        answer = truncate_answer(tok, user, answer, m["target_tokens"])
    x, mask = tokenize_chat(tok, user, answer)
    if token_hash(x, mask) != m["token_hash"]:
        wrong.append(m["id"])
    items.append({k: m[k] for k in ("id", "set", "source_idx", "split")} | {"user": user, "assistant": answer})
    ids.append(torch.tensor(x))
    masks.append(torch.tensor(mask))
if wrong:
    raise SystemExit(f"{len(wrong)} items do not match the post's tokens, e.g. {wrong[:5]}")

with open(PROBE, "w") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
torch.save({"ids": [r["id"] for r in items], "input_ids": ids, "mask": masks}, TOKENS)
print(f"{len(items)} items, every token sequence matches the post; wrote {PROBE.parent}")
