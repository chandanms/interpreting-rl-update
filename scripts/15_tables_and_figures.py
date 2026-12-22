"""Every number, table and figure in the post, from the files in results/. CPU, about a minute.

Works on a fresh clone: the results it needs are shipped, except for Figures 1 and 4. Those two show dataset text and
model answers, so they need the full pipeline (scripts 01 to 06, and 08, 09 and 11 respectively).

    uv run python scripts/15_tables_and_figures.py [--figures fig_acc fig_layers fig_enough]
"""
import argparse
import csv
import json

import numpy as np

from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_LAYERS, N_NEURONS, SFT
from rlupdate.firings import load_poles
from rlupdate.labels import summarise
from rlupdate.neurons import load_sets
from rlupdate.paths import FIGURES, RESULTS
from rlupdate.probe import main_problem_ids, manifest, read_table
from rlupdate.stats import Gain, wilson

STEPS = [0, *range(200, 2601, 200)]


def load(name):
    return json.loads((RESULTS / name).read_text())


# ------------------------------------------------------------------ results
def interventions():
    """Shares of the accuracy gain for every weight intervention, and differences from the matched random controls."""
    _, acc = read_table(RESULTS / "accuracy" / "interventions.csv")
    gain = Gain(acc["before"], acc["after"])
    share = {k: gain.share(v, revert=k.startswith("revert")) for k, v in acc.items() if k not in ("before", "after")}
    pairs = {"neurons": ("learned20", ["random20"]), "directions_mlp": ("directions_mlp", ["random_directions_mlp"]),
             "directions_all": ("directions_all", ["random_directions_all", "random_directions_all_seed1"])}
    difference = {}
    for side in ("graft", "revert"):
        for name, (part, controls) in pairs.items():
            x = [acc[f"{side}_{c}"] for c in controls if f"{side}_{c}" in acc]
            difference[f"{side}_{name}"] = gain.difference(acc[f"{side}_{part}"], x, side == "revert")
    return {"accuracy": {k: float(v.mean()) for k, v in acc.items()}, "share": share, "difference": difference}


def strong_firings():
    """The same for the token-level interventions, which run in Hugging Face transformers with their own baseline."""
    _, acc = read_table(RESULTS / "accuracy" / "strong_firings.csv")
    after = read_table(RESULTS / "accuracy" / "interventions.csv")[1]["after"]
    gain = Gain(acc["before"], after)
    share = {k: gain.share(v, k.startswith("revert")) for k, v in acc.items() if k != "before"}
    return {"accuracy": {"before": float(acc["before"].mean()), "after": float(after.mean())}, "share": share,
            "difference": {"graft": gain.difference(acc["strong"], acc["random"]),
                           "revert": gain.difference(acc["revert_strong"], acc["revert_random"], True)},
            "replaced": load("strong_firings/replaced.json")["strong"]}


def layer_changes():
    """How much each pole's mean activation on the worked solutions changed (Figure 2)."""
    means = np.load(RESULTS / "activation_change" / "pole_means.npz")
    out = {}
    for pole in ("pos", "neg"):
        sft, before, after = (means[f"{m}_{pole}"].astype(float) for m in (SFT, BEFORE, AFTER))
        offset = np.quantile(before, 0.05, axis=1, keepdims=True)
        out[pole] = {"offset": offset, "sft": sft, "before": before, "after": after,
                     "rl": np.log2((after + offset) / (before + offset)), "dpo": np.log2((before + offset) / (sft + offset))}
    return out


def direction_stats():
    m = load("directions/matrices.json")
    out = {}
    for scope, keep in (("mlp", ".mlp."), ("attention", ".self_attn."), ("all", ".")):
        rows = [r for t, r in m.items() if keep in t]
        energy = sum(r["energy"] for r in rows)
        out[scope] = {"median_k": float(np.median([r["k"] for r in rows])), "energy": energy,
                      "selected": sum(r["energy_selected"] for r in rows) / energy,
                      "top16": sum(r["energy_top16"] for r in rows) / energy}
    return out


def post_numbers() -> list[tuple[str, str, float, str]]:
    """(section, what, value, script that produces it) for the numbers quoted in the text."""
    _, acc = read_table(RESULTS / "accuracy" / "checkpoints.csv")
    labels = summarise(load("labels/judged.json"), load_poles())
    v, s, d, layers = interventions(), strong_firings(), direction_stats(), layer_changes()
    big = max(float((np.abs(layers[p]["rl"][:14]) > np.log2(1.25)).sum()) for p in layers)
    swap, planted = load("activation_change/input_swap.json"), load("activation_change/planted_edit.json")["found_in_top_1pct"]
    grafts, neurons = load("activation_change/direction_grafts.json"), load("directions/neurons.json")
    l14 = neurons["by_layer"][14]
    rows = [
        ("1", "accuracy before RL", acc[BEFORE].mean(), "02"), ("1", "accuracy after RL", acc[AFTER].mean(), "02"),
        ("2.1", "detection before RL (top 0.1%)", labels["all"]["before_top0.1"]["mean"], "05"),
        ("2.1", "detection after RL (top 0.1%)", labels["all"]["after_top0.1"]["mean"], "05"),
        ("2.1", "detection, shuffled descriptions", labels["all"]["shuffled_top0.1"]["mean"], "05"),
        ("2.1", "detection of new firings", labels["new_firings"]["all"]["accuracy"], "05"),
        ("2.1", "number of new-firing pairs", labels["new_firings"]["all"]["n"], "05"),
        ("appendix", "new firings, more active poles", labels["new_firings"]["more_active"]["accuracy"], "05"),
        ("appendix", "new firings, less active poles", labels["new_firings"]["less_active"]["accuracy"], "05"),
        ("3", "poles changed by >25% in layers 0-13", big, "03"),
        ("3", "edited neurons found by relative change", planted["relative_change"], "08"),
        ("3", "edited neurons found by difference", planted["difference"], "08"),
        ("3", "activation change from inputs", swap["share_from_inputs"], "07"),
        ("3.1", "baseline accuracy, strong firings", s["accuracy"]["before"], "12"),
        ("3.1", "contributions replaced at strong firings", s["replaced"], "12"),
        *[("3.1", f"share of gain, {k}", s["share"][k]["share"], "12") for k in s["share"]],
        ("3.1", "baseline accuracy, weight interventions", v["accuracy"]["before"], "11"),
        ("3.1", "updated accuracy, both", v["accuracy"]["after"], "11"),
        *[("4-5", f"share of gain, {k}", v["share"][k]["share"], "11") for k in v["share"]],
        ("5.1", "directions per MLP matrix (median)", d["mlp"]["median_k"], "09"),
        ("5.1", "directions per attention matrix (median)", d["attention"]["median_k"], "09"),
        ("5.1", "share of squared change selected", d["all"]["selected"], "09"),
        ("5.2", "activation change, selected directions", grafts["selected_directions"], "13"),
        ("5.2", "activation change, rest of update", grafts["rest_of_update"], "13"),
        ("5.3", "layer 14 largest net share, update", l14["update"]["largest_net_share"], "14"),
        ("5.3", "layer 14 largest net share, random", l14["random"]["largest_net_share"], "14"),
        ("5.3", "neuron 2915, share of one direction", neurons["neuron_2915"]["share"], "14"),
        ("5.3", "neurons for half the total, update", neurons["median_neurons_for_half"]["update"], "14"),
        ("5.3", "neurons for half the total, random", neurons["median_neurons_for_half"]["random"], "14")]
    return [(a, b, float(x), f"scripts/{src}") for a, b, x, src in rows]


# ------------------------------------------------------------------ tables
def write_tables():
    def ci(e, key="mean", f="{:.2f}"):
        lo, hi = e["ci"] if "ci" in e else (e["lo"], e["hi"])
        return f"{f.format(e[key])} [{f.format(lo)}, {f.format(hi)}]"

    def fold(e):
        return "×{:.2f} [{:.2f}, {:.2f}]".format(*(2 ** e[k] for k in ("mean", "lo", "hi")))
    labels = summarise(load("labels/judged.json"), load_poles())["all"]
    dmg, v = load("firing_damage/summary.json"), interventions()
    three = "{:.3f}"
    lines = ["# Numbers and tables in the post", "", "Generated by `scripts/15_tables_and_figures.py`.", "",
             "## Table 2: firing, label and effect of 685 poles", "",
             "| Property | Before vs after RL | Reference | Control |", "|---|---|---|---|",
             f"| Which texts make it fire hardest (rank correlation) | {ci(dmg['location']['before_vs_after'], f=three)} | "
             f"SFT vs DPO: {ci(dmg['location']['sft_vs_before'], f=three)} | random neuron: {ci(dmg['location']['random_neuron'], f=three)} |",
             f"| Description picks the firing (chance 0.5) | {labels['before_top0.1']['mean']:.3f} → "
             f"{ci(labels['after_top0.1'], f=three)} | | shuffled: {ci(labels['shuffled_top0.1'], f=three)} |",
             f"| Damage by firing strength (rank correlation) | {ci(dmg['profile']['before_vs_after'], f=three)} | "
             f"other half of the texts: {ci(dmg['profile']['reference'], f=three)} | |",
             f"| Total damage (fold change) | {fold(dmg['abs_log2_total']['before_vs_after'])} | "
             f"other half of the texts: {fold(dmg['abs_log2_total']['reference'])} | |",
             "", "## Table 3: share of the accuracy gain", "",
             "| Part of the update | Graft | Random control | Difference | Revert | Random control | Difference |",
             "|---|---|---|---|---|---|---|"]
    for title, part, control, diff in (("Learned 20% of MLP neurons", "learned20", "random20", "neurons"),
                                       ("Selected directions, MLP", "directions_mlp", "random_directions_mlp", "directions_mlp"),
                                       ("Selected directions, all matrices", "directions_all", "random_directions_all", "directions_all")):
        lines.append(f"| {title} | " + " | ".join(
            x for side in ("graft", "revert") for x in (ci(v["share"][f"{side}_{part}"], "share"),
                                                        ci(v["share"][f"{side}_{control}"], "share"),
                                                        ci(v["difference"][f"{side}_{diff}"], "diff", "{:+.2f}"))) + " |")
    for title, g, r in (("All MLP neurons", "graft_mlp", "revert_mlp"), ("Rest of the MLP update", "graft_rest_mlp", None),
                        ("Whole update, scaled down", "graft_scaled_all", None)):
        lines.append(f"| {title} | {ci(v['share'][g], 'share')} | | | {ci(v['share'][r], 'share') if r else ''} | | |")
    lines += ["", "The random control for the all-matrix graft has a second seed: "
              f"{ci(v['share']['graft_random_directions_all_seed1'], 'share')}. The difference is against the mean of the two.",
              "", "## Numbers quoted in the text", "", "| Section | Quantity | Value | Script |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {x:.4g} | `{src}` |" for a, b, x, src in post_numbers()]
    counts = {(s, p): sum(r["set"] == s and r["split"] == p for r in manifest()) for s in ("reasoning", "control") for p in ("main", "heldout")}
    lines += ["", f"Texts: {counts['reasoning', 'main']} maths and {counts['control', 'main']} control in the main split; "
              f"{counts['reasoning', 'heldout']} and {counts['control', 'heldout']} held out and unused."]
    (RESULTS / "post_numbers.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS / 'post_numbers.md'}")


# ------------------------------------------------------------------ figures
def write_page(name, data):
    """One self-contained HTML file: template, style, data and script."""
    src = FIGURES / "src"
    page = (src / f"{name}.html").read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    for tag, new in (('<link rel="stylesheet" href="tokens.css">', f"<style>\n{(src / 'tokens.css').read_text()}</style>"),
                     (f'<script src="data/{name}.js"></script>', f"<script>window.POST_DATA = {{{name}: {payload}}};</script>"),
                     (f'<script src="figures/{name}.js"></script>',
                      f"<script>\n{(src / 'helpers.js').read_text()}\n{(src / f'{name}.js').read_text()}</script>")):
        page = page.replace(tag, new)
    (FIGURES / f"{name}.html").write_text(page)
    print(f"wrote {FIGURES / f'{name}.html'}")


def three_digits(x):
    return float(f"{x:.3g}")


def fig_acc():
    _, acc = read_table(RESULTS / "accuracy" / "checkpoints.csv")
    names = [BEFORE] + [f"rl1_step_{s:04d}" for s in STEPS[1:]]
    return {"n_items": len(acc[BEFORE]), "points": [{"step": s, **wilson(acc[n])} for s, n in zip(STEPS, names)]}


def fig_layers(n_shown=512):
    rng = np.random.default_rng(0)
    sample = [np.sort(rng.choice(D_MLP, n_shown, replace=False)) for _ in range(N_LAYERS)]
    poles = {}
    for pole, d in layer_changes().items():
        activity = np.log10(d["before"] + d["offset"])
        poles[pole] = [{
            "e": float(d["offset"][l, 0]), "lo": float(np.quantile(activity[l], .01)), "hi": float(np.quantile(activity[l], .99)),
            "n": n.tolist(), "sft": [three_digits(x) for x in d["sft"][l, n]], "dpo": [three_digits(x) for x in d["before"][l, n]],
            "rl": [three_digits(x) for x in d["after"][l, n]],
            **{f"med_{k}": float(np.median(np.abs(d[key][l]))) for k, key in (("rl", "rl"), ("sd", "dpo"))},
            **{f"big_{k}": float((np.abs(d[key][l]) > np.log2(1.25)).mean()) for k, key in (("rl", "rl"), ("sd", "dpo"))}}
            for l, n in enumerate(sample)]
    return {"n_items": len(main_problem_ids()), "n_per_layer": n_shown, "poles": poles}


def fig_enough():
    v, d, sets = interventions(), direction_stats(), load_sets()
    energy = np.load(RESULTS / "directions" / "neuron_energy.npz")["total"].astype(float)

    def neurons(name):  # share of the MLP update's squared size
        return float(np.mean([energy[sets[f"{name}_{h}"]].sum() for h in "AB"]) / energy.sum())

    def point(x, key, label):
        return {"x": x, "y": v["share"][key]["share"], "ci": v["share"][key]["ci"], "label": label}
    mlp = d["mlp"]["energy"] / d["all"]["energy"]
    whole = point(1.0, "graft_mlp", "all")
    return {
        "add": {
            "neurons": [point(neurons(f"learned{p}"), f"graft_learned{p}", f"{p}%") for p in (1, 5, 20)] + [whole],
            "random_neurons": [point(neurons(f"random{p}"), f"graft_random{p}", f"{p}%") for p in (1, 5, 20)] + [whole],
            "directions": [point(d["mlp"]["top16"], "graft_top16_mlp", "top 16"),
                           point(d["mlp"]["selected"], "graft_directions_mlp", "RL's ~110 per matrix"),
                           {**whole, "label": "whole MLP update"}],
            "controls": [point(16 / 2048, "graft_random16_mlp", "RL's update on 16 random dimensions"),
                         point(1 - d["mlp"]["selected"], "graft_rest_mlp", "rest of the update"),
                         point(d["mlp"]["selected"], "graft_random_directions_mlp", "random directions, same size")]},
        "revert": {
            "neurons": [point(neurons("learned20") * mlp, "revert_learned20", "learned 20%"),
                        point(mlp, "revert_mlp", "all MLP neurons")],
            "random_neurons": [point(neurons("random20") * mlp, "revert_random20", "random 20%")],
            "directions": [point(d["all"]["selected"], "revert_directions_all", "RL's directions")],
            "controls": [point(d["all"]["selected"], "revert_random_directions_all", "random directions, same size")]},
        "acc_dpo": v["accuracy"]["before"], "acc_rl": v["accuracy"]["after"], "n_items": len(main_problem_ids()),
        "mlp_share_of_all": mlp}


def fig1(n_levels=32, n_dots=60, width=0.05, n_problems=30):
    """Landscapes of example poles: firing strength against the damage done by removing the firing."""
    from rlupdate.checkpoints import load_tokenizer
    from rlupdate.firings import load_traces
    from rlupdate.probe import load_probe

    featured = {"L10N5669pos": "A pole RL left alone", "L15N3178pos": "A pole RL turned down",
                "L14N2915pos": "Damage on weak gate-closed firings", "L9N2800neg": "A vague label"}
    if not (RESULTS / "firing_damage" / "firings.npz").exists():
        return None
    f = dict(np.load(RESULTS / "firing_damage" / "firings.npz"))
    texts, judged, probe, tok = load("labels/descriptions.json"), load("labels/judged.json"), load_probe(), load_tokenizer()
    traces = load_traces(probe)
    start = np.searchsorted(traces.item, np.arange(len(probe.ids)))
    with open(RESULTS / "firing_damage" / "per_pole.csv") as fh:
        damage = {r["uid"]: r for r in csv.DictReader(fh)}
    studied = load_poles()
    index = {p["uid"]: j for j, p in enumerate(studied)}
    order = [*featured, *(p["uid"] for p in studied if "random" in p["groups"] and p["uid"] not in featured)]
    rng, poles, items = np.random.default_rng(1), [], {}
    for uid in order:
        j, p = index[uid], studied[index[uid]]
        here = np.flatnonzero(f["pole"] == j)
        top, sides = float(f["strength"][here].max()), {}
        for m, name in enumerate(("dpo", "2600")):
            k = here[f["model"][here] == m]
            in_other_model = traces.strength("after" if m == 0 else "before", p)
            s, kl, is_open = f["strength"][k], f["damage"][k].astype(float), f["gate_open"][k]
            levels = np.linspace(0, s.max(), n_levels)
            w = np.exp(-0.5 * ((s[None] - levels[:, None]) / (width * top)) ** 2)
            mean, open_share = (w * kl).sum(1) / w.sum(1), (w * kl * is_open).sum(1) / np.maximum((w * kl).sum(1), 1e-30)
            band, dots = np.minimum((s / s.max() * 12).astype(int), 11), []
            for i in np.concatenate([rng.permutation(np.flatnonzero(band == b))[:n_dots // 12] for b in range(12)]):
                row, pos = int(f["item"][k[i]]), int(f["position"][k[i]])
                number = items.setdefault(row, len(items))
                other = float(in_other_model[start[row] + pos - traces.position[start[row]]]) / f["scale"][j]
                dots.append([round(float(s[i]), 3), three_digits(kl[i]), int(is_open[i]), round(float(rng.random()), 2),
                             number, pos, round(other, 3)])
            sides[name] = {"n": len(k), "dots": dots, "levels": [[round(float(y), 3), three_digits(a), round(float(o), 3)]
                                                               for y, a, o, n in zip(levels, mean, open_share, w.sum(1)) if n >= 3]}
        d, scores = damage[uid], judged[uid]
        poles.append({**{k: p[k] for k in ("uid", "layer", "neuron", "pole")}, "head": featured.get(uid), "random": "random" in p["groups"],
                      "label": texts[uid]["label"], "desc": texts[uid]["description"],
                      "score": {"n": len(scores["before_top0.1"]), **{k: float(np.mean(scores[c])) for k, c in (
                          ("dpo", "before_top0.1"), ("2600", "after_top0.1"), ("shuffled", "shuffled_top0.1"))}},
                      "gate_dmg": {"dpo": float(d["open_share_before"]), "2600": float(d["open_share_after"])},
                      "rho": float(d["profile_all_texts"]), "ratio": 2 ** float(d["log2_total_all_texts"]),
                      "land": {"top": round(top, 4), "ck": sides}})
    maths = [i for i, r in enumerate(probe.items) if r["set"] == "reasoning"]
    show = set(np.random.default_rng(0).choice(maths, n_problems, replace=False).tolist())  # text of 30 GSM1k problems only
    vocab, out = {}, []
    for row in items:
        ids, mask = probe.tokens(row)
        tokens = ids[0, mask].tolist() if row in show or not probe.is_maths[row] else []
        out.append({"p0": int(np.flatnonzero(mask.numpy())[0]), "t": [vocab.setdefault(t, len(vocab)) for t in tokens]})
    sources = ["gsm1k" if probe.is_maths[r] else "no_robots" for r in items]
    return {"poles": poles, "items": out, "item_src": sources, "vocab": [tok.decode([t]) for t in vocab], "ctx": (12, 4),
            "n_items": 30, "sources": sorted(set(sources))}


def fig2(layer=7, n_zoom=120, crop=40, n_examples=24):
    """What each reversion removes from the update, and which problems it breaks (Figure 4 in the post)."""
    from rlupdate.checkpoints import load_state_dict
    from rlupdate.directions import BASES, load_bases, selected
    from rlupdate.olmes import RUNS, answers, problems

    conditions = [("rl", "ref", "Nothing undone (RL model, step 2600)", "after"), ("dpo", "ref", "Everything undone (DPO model)", "before"),
                  ("n_mask20", "neurons", "The learned 20% of neurons (trained to recover RL when added to DPO)", "revert_learned20"),
                  ("n_rand20", "neurons", "A random 20% of neurons", "revert_random20"),
                  ("d_all", "directions", "RL's directions everywhere", "revert_directions_all"),
                  ("d_rand", "directions", "Random directions of the same size and spectrum, subtracted (RL's update left in place)",
                   "revert_random_directions_all")]
    runs = {v: [f"{v}_A", f"{v}_B"] if v.endswith("20") else [v] for *_, v in conditions}
    if not BASES.exists() or not all((RUNS / r / "DONE").exists() for rs in runs.values() for r in rs):
        return None
    _, acc = read_table(RESULTS / "accuracy" / "interventions.csv")
    v, sets, matrices, bases = interventions(), load_sets(), load("directions/matrices.json"), load_bases()
    energy = np.load(RESULTS / "directions" / "neuron_energy.npz")
    ids, groups = main_problem_ids(), {(0, 1): "gained", (1, 1): "both", (1, 0): "lost", (0, 0): "neither"}
    kind = [groups[int(b), int(a)] for b, a in zip(acc["before"], acc["after"])]
    order = sorted(range(len(ids)), key=lambda i: (list(groups.values()).index(kind[i]), i))
    member = {c: np.isin(np.arange(N_NEURONS), sets[f"{s}20_A"]) for c, s in (("n_mask20", "learned"), ("n_rand20", "random"))}

    blocks, removed = [], {c[0]: [] for c in conditions}
    for l in range(N_LAYERS):
        here, blocks_l, removed_l = slice(l * D_MLP, (l + 1) * D_MLP), {}, {c: {} for c in removed}
        for name, prefix in (("attn", "self_attn"), ("mlp", "mlp")):
            rows = [r for t, r in matrices.items() if t.startswith(f"{l}.{prefix}.")]
            total, part = sum(r["energy"] for r in rows), sum(r["energy_selected"] for r in rows)
            blocks_l[name] = {"energy": total, "spike_frac": part / total}
            for c in removed:
                r = {"dpo": (1, 1), "d_all": (1, 0)}.get(c, (0, 0))  # share of (selected, remaining) change removed
                if c in member and name == "mlp":
                    m, t, s = member[c][here], energy["total"][here].astype(float), energy["selected"][here].astype(float)
                    r = (s[m].sum() / s.sum(), (t - s)[m].sum() / (t - s).sum())
                removed_l[c][name] = [round(float(x), 4) for x in r]
        blocks.append(blocks_l)
        for c in removed:
            removed[c].append(removed_l[c])
    whole = sum(b[n]["energy"] for b in blocks for n in b)

    def fraction(c):
        return sum(b[n]["energy"] * (b[n]["spike_frac"] * r[n][0] + (1 - b[n]["spike_frac"]) * r[n][1])
                   for b, r in zip(blocks, removed[c]) for n in b) / whole
    out = [{"id": c, "group": g, "label": label, "acc": v["accuracy"][name],
            "share_lost": v["share"][name]["share"] if name in v["share"] else float(c == "dpo"),
            "ci": v["share"][name]["ci"] if name in v["share"] else None, "frac_change_removed": fraction(c),
            "layers": removed[c], "correct": "".join(str(int(acc[name][i])) for i in order)} for c, g, label, name in conditions]

    here = np.sort(np.random.default_rng(1).choice(D_MLP, n_zoom, replace=False)) + layer * D_MLP
    share = energy["selected"] / energy["total"]
    zoom = {"layer": layer, "layer_spike_frac_median": float(np.median(share[layer * D_MLP:(layer + 1) * D_MLP])), "neurons": [
        {"n": int(n % D_MLP), "total": float(energy["total"][n]), "spike": float(energy["selected"][n]),
         "mask20": bool(member["n_mask20"][n]), "rand20": bool(member["n_rand20"][n])} for n in here]}

    tag, key = f"{layer}.mlp.up_proj", f"model.layers.{layer}.mlp.up_proj.weight"
    dw = load_state_dict(AFTER)[key].float() - load_state_dict(BEFORE)[key].float()
    part, s = selected(dw, bases[tag], tag), bases[tag]
    right = s["Q"][:, 0]                    # the update's leading direction, and how much each neuron takes part in it
    left = dw @ right

    def largest(x):
        i = x.abs().argsort(descending=True)[:crop]
        return i[x[i].argsort()]
    r, c = largest(left), largest(right)
    view = {"matrix": f"layer {layer} up_proj", "rows": r.tolist(), "cols": c.tolist(),
            **{k: [bool(member[n][layer * D_MLP + int(x)]) for x in r] for k, n in (("mask20", "n_mask20"), ("rand20", "n_rand20"))},
            **{k: m[r][:, c].tolist() for k, m in (("full", dw), ("spike", part), ("rest", dw - part))}}

    rng, gained = np.random.default_rng(0), [i for i in range(len(ids)) if kind[i] == "gained"]
    back = [i for i in gained if not acc["revert_directions_all"][i]]
    kept = [i for i in gained if acc["revert_directions_all"][i]]
    n_back = round(n_examples * len(back) / len(gained))
    chosen = sorted([*rng.choice(back, n_back, replace=False), *rng.choice(kept, n_examples - n_back, replace=False)])
    text, gsm = {c: {k: a for r in runs[name] for k, a in answers(r).items()} for c, _, _, name in conditions}, problems()
    examples = [{"id": ids[i], "index": order.index(i), "question": gsm[ids[i]]["question"], "gold": str(gsm[ids[i]]["answer"]),
                 "answers": {c: {"correct": int(acc[name][i]), "text": text[c][ids[i]].strip()} for c, _, _, name in conditions}}
                for i in chosen]
    dirs = {g: {"median": float(np.median([m["k"] for t, m in matrices.items() if f".{g}." in t]))} for g in ("mlp", "self_attn")}
    return {"n_items": len(ids), "n_gained": len(gained), "kinds": [kind[i] for i in order], "conditions": out, "blocks": blocks,
            "dirs": dirs, "zoom": zoom, "crop": view, "examples": examples}


BUILDERS = {"fig_acc": fig_acc, "fig1": fig1, "fig_layers": fig_layers, "fig_enough": fig_enough, "fig2": fig2}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", nargs="*", choices=list(BUILDERS), default=list(BUILDERS))
    args = ap.parse_args()
    write_tables()
    for name in args.figures:
        data = BUILDERS[name]()
        if data is None:
            print(f"{name}: skipped, it needs outputs that are not shipped (see README.md)")
        else:
            write_page(name, data)
