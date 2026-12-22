# From neurons to directions: interpreting an RL update

Code and results for the blog post of the same name. The post asks what reinforcement learning changed inside
OLMo 2 1B when its GSM1k accuracy rose from 45.9% to 58.3%, first neuron by neuron and then through the singular
directions of the weight update.

## Check the numbers without a GPU

The results behind every number are in `results/`. This rebuilds the tables, three of the figures and a list of the
numbers quoted in the text, in under a minute:

```bash
uv sync
uv run python scripts/15_tables_and_figures.py   # writes results/post_numbers.md and figures/*.html
uv run pytest
```

`results/post_numbers.md` names the script that produces each number.

## Run it from scratch

The worked solutions that the models read in the activation experiments are not published (see
[below](#what-is-not-included)). Without them you can run 01, 02, 09, 11 and 15, which cover the accuracy results and the
singular directions. Scripts 03 to 08, 10 and 12 to 14 need them; their code and results are here to read and check.

Run the scripts in order. Times are for one Tesla T4 (16 GB). The checkpoints are about 3 GB each and are downloaded from
Hugging Face at pinned commits into `models/`.

| Script | What it does | In the post | Time |
|---|---|---|---|
| `01_build_probe_set.py` | downloads the two datasets, rebuilds the texts and checks their token hashes | Section 1 | minutes, CPU |
| `02_evaluate_checkpoints.py` | accuracy of 14 checkpoints | Section 1, Figure S1 | 10 min each |
| `03_extract_activations.py` | mean and peak activation of every neuron on every text | Section 3, Figure 2 | 10 min each |
| `04_trace_firings.py` | token-level activations of the 685 studied poles | Section 2 | 10 min |
| `05_label_neurons.py` | describes each pole and tests the description | Section 2.1, Table 2, Figure 1 | paid API, about 7,500 calls |
| `06_firing_damage.py` | effect of removing each firing | Section 2.2, Table 2, Figure 1 | 2 h per checkpoint |
| `07_input_swap.py` | changed inputs or changed weights? | Section 3 | 15 min |
| `08_planted_edit.py` | do the rankings find neurons that were edited? | Section 3 | 10 min |
| `09_select_directions.py` | singular directions above the rounding baseline | Section 5.1 | 5 min |
| `10_learn_neuron_masks.py` | learns which neurons to update | Section 4 | 2 h |
| `11_evaluate_variants.py` | accuracy of the 25 weight interventions | Sections 4 and 5, Table 3, Figures 3 and 4 | 10 min each |
| `12_strong_firings.py` | grafts at strong firings only | Section 3.1 | 1.5 h per rule |
| `13_direction_activations.py` | do the directions reproduce the activation changes? | Section 5.2 | 15 min |
| `14_direction_neurons.py` | which neurons write along the directions | Section 5.3 | 5 min |
| `15_tables_and_figures.py` | tables, figures and the list of numbers | all | 1 min, CPU |

Each script's docstring says what it needs. `--limit N`, where a script has it, runs a small smoke test. The shipped
results let you start in the middle: for example, 11 can use the shipped neuron sets without running 10. Running a
script replaces the shipped file. To keep both, set `RLUPDATE_RESULTS` to another folder (copy `results/` there first).
`RLUPDATE_MODELS` and `RLUPDATE_ACTIVATIONS` move the large folders in the same way.

Figures 1 and 4 show dataset text and model answers, so their built pages are not shipped. Script 15 builds them once
scripts 01 to 06 (Figure 1) or 01, 09 and 11 (Figure 4) have run.

### Setup

Python 3.11 and [uv](https://docs.astral.sh/uv/). `uv sync` installs the main environment. Scripts 02 and 11 run
[OLMES](https://github.com/allenai/olmes) with vLLM in a second environment, because their pinned versions conflict:

```bash
uv venv eval/.venv --python 3.11
uv pip install --python eval/.venv/bin/python -r eval/requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

Script 05 needs `uv run --extra labels`, an `OPENAI_API_KEY` and, for another provider, `OPENAI_BASE_URL`. Look at the
prompts first with `--dry-run`. It sends excerpts of the datasets to the provider.

### How closely a rerun matches

- Activations and firing damage are bit-identical on the same GPU type and library versions.
- Greedy accuracy can change by a few problems with another GPU or vLLM attention backend. All numbers in the post use
  `TRITON_ATTN` in fp16.
- Learned neuron sets and generated descriptions vary between runs. The ones used in the post are shipped.
- Script 09 uses the shipped direction counts. `--recount` repeats the rounding simulation, which can move a count by
  about one.
- Confidence intervals use 2,000 bootstrap samples with a fixed seed. Some endpoints in the post came from another seed
  and differ by up to 0.03.

## Layout

```
rlupdate/   library: checkpoints, probe set, activations, neurons, directions, variants, evaluation, statistics
scripts/    one script per step, in the order above
data/       pinned commits, the list of texts, the studied poles and other fixed inputs
results/    results behind the post, without dataset text
figures/    built figures, and their HTML and JavaScript in figures/src
eval/       pinned OLMES environment
```

Names used in the code: `before` is the DPO checkpoint that RL started from (`dpo`), `after` is step 2600 of the
published RL run (`rl1_step_2600`), and `sft` is the checkpoint before DPO. A *pole* is one sign of a neuron's
activation. *Graft* adds part of the update to `before`; *revert* removes it from `after`.

## What is not included

- **Dataset text.** [GSM1k](https://huggingface.co/datasets/ScaleAI/gsm1k) and
  [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) (CC BY-NC 4.0) are downloaded by script 01.
- **The worked solutions.** The 1,114 GSM1k solutions were written by `gpt-6.1-sol` and kept only if the answer and every
  equation were correct. They follow the problems closely, so they are held back to keep GSM1k useful as a test set.
  Script 01 reads them from `data/gsm1k_solutions.jsonl` (one `{"id", "solution"}` per line) and checks that the
  resulting tokens are the ones used in the post.
- **How some fixed inputs were made.** The scan for GSM1k problems that appear in the training data
  (`data/gsm1k_removed.csv` has the result) and the calibration of the planted edit's size.
- **The held-out third of the texts.** It is listed in `data/probe_manifest.jsonl` and was not used.

## Licence

The code is under the Apache License 2.0 (`LICENSE`). GSM1k, No Robots and the OLMo 2 checkpoints keep their own terms.
