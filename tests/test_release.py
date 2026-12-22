"""Checks on the shipped files and the small functions behind the numbers. No GPU or downloads; a few seconds."""
import csv
import json

import numpy as np
import pytest
import torch

from rlupdate import directions
from rlupdate.activations import active_units, pole_stats, pseudocount, relative_change, to_units
from rlupdate.checkpoints import AFTER, BEFORE, D_MLP, N_LAYERS, N_NEURONS
from rlupdate.firings import classify, load_poles
from rlupdate.labels import parse_choices, parse_label, summarise
from rlupdate.neurons import load_sets
from rlupdate.olmes import exact_match
from rlupdate.paths import DATA, ROOT
from rlupdate.probe import crossfit_halves, main_problem_ids, read_table
from rlupdate.stats import Gain, projection_share, wilson
from rlupdate.variants import VARIANTS

RESULTS = ROOT / "results"  # the shipped results, whatever RLUPDATE_RESULTS says


# ------------------------------------------------------------------ the numbers in the post
def test_accuracy():
    ids, acc = read_table(RESULTS / "accuracy" / "checkpoints.csv")
    assert ids == main_problem_ids() and len(ids) == 743 and len(acc) == 14
    assert round(100 * acc[BEFORE].mean(), 1) == 45.9 and round(100 * acc[AFTER].mean(), 1) == 58.3


@pytest.mark.parametrize("variant, share", [
    ("graft_mlp", .67), ("revert_mlp", .45), ("graft_learned20", .44), ("graft_random20", .10), ("revert_learned20", .18),
    ("revert_random20", .11), ("graft_directions_mlp", .59), ("revert_directions_mlp", .37), ("graft_directions_all", .73),
    ("revert_directions_all", .82), ("graft_random_directions_all", -.02), ("revert_random_directions_all", 0)])
def test_shares_of_the_gain(variant, share):
    _, acc = read_table(RESULTS / "accuracy" / "interventions.csv")
    assert set(acc) == set(VARIANTS)
    got = Gain(acc["before"], acc["after"], n_boot=2).share(acc[variant], variant.startswith("revert"))["share"]
    assert got == pytest.approx(share, abs=.0051)


def test_labels():
    s = summarise(json.loads((RESULTS / "labels" / "judged.json").read_text()), load_poles())
    for condition, value in (("before_top0.1", .760), ("after_top0.1", .751), ("shuffled_top0.1", .502)):
        assert s["all"][condition]["mean"] == pytest.approx(value, abs=6e-4)
    assert s["new_firings"]["all"]["n"] == 353 and round(s["new_firings"]["all"]["accuracy"], 2) == .62


# ------------------------------------------------------------------ shipped inputs are consistent
def test_poles():
    poles = load_poles()
    uids = {p["uid"] for p in poles}
    assert len(poles) == len(uids) == 685
    assert all(p["uid"] == f"L{p['layer']}N{p['neuron']}{p['pole']}" for p in poles)
    assert set(json.loads((RESULTS / "labels" / "descriptions.json").read_text())) == uids
    assert set(json.loads((DATA / "shuffled_labels.json").read_text())) == uids
    with open(RESULTS / "firing_damage" / "per_pole.csv") as f:
        assert {r["uid"] for r in csv.DictReader(f)} == uids


def test_neuron_sets():
    sets, halves = load_sets(), crossfit_halves()
    assert set(halves["A"]) | set(halves["B"]) == set(main_problem_ids()) and not set(halves["A"]) & set(halves["B"])
    for p in (1, 5, 20):
        for h in "AB":
            learned, random = np.array(sets[f"learned{p}_{h}"]), np.array(sets[f"random{p}_{h}"])
            assert len(learned) == len(random) == round(p / 100 * N_NEURONS)
            assert not np.intersect1d(learned, random).size
            assert np.array_equal(*(np.bincount(x // D_MLP, minlength=N_LAYERS) for x in (learned, random)))


def test_direction_counts():
    counts = json.loads((DATA / "direction_counts.json").read_text())
    assert set(counts) == {tag for tag, _ in directions.matrices()} and len(counts) == 112


# ------------------------------------------------------------------ functions
def test_units_split_each_pole_by_gate():
    a, gate = torch.tensor([[2., -1.], [-4., 3.]]), torch.tensor([[1., -1.], [-1., 1.]])
    s = pole_stats(a, gate)
    assert s["pos_mean"].tolist() == [1, 1.5] and s["neg_mean"].tolist() == [2, .5]
    assert s["closed_pos_mean"].tolist() == [0, 0] and s["closed_neg_mean"].tolist() == [2, .5]
    x = {k: np.zeros((N_LAYERS, D_MLP)) for k in s}
    x["pos_mean"][0, 0], x["closed_pos_mean"][0, 0] = 3, 1
    units = to_units(x)
    assert units[0] == 2 and units[2 * N_NEURONS] == 1 and units.sum() == 3


def test_relative_change_subtracts_the_control():
    before = np.ones((2, 4 * N_NEURONS))
    c = pseudocount(before)
    assert np.allclose(c, .1) and active_units(before, before, c).all()
    after = before * np.array([[2.], [2.]])
    assert np.allclose(relative_change(after, before, c), 0)


def test_direction_parts():
    dw = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
    for tag, q in (("0.mlp.gate_proj", Vh.T), ("0.mlp.down_proj", U)):
        b = {"Q": q, "s": S, "k": 5}
        part = directions.selected(dw, b, tag)
        assert torch.allclose(part, (U[:, :5] * S[:5]) @ Vh[:5], atol=1e-5)
        assert torch.allclose(part + directions.rest(dw, b, tag), dw, atol=1e-6)
        random = directions.random_directions()(dw, b, tag)
        assert torch.allclose(torch.linalg.svdvals(random)[:5], S[:5], rtol=1e-4)


def test_gain():
    before, after = np.array([0., 0, 0, 1]), np.array([1., 1, 0, 1])
    x = np.array([1., 0, 0, 1])
    g = Gain(before, after, n_boot=1)
    assert g.share(x)["share"] == .5 and g.share(x, revert=True)["share"] == .5
    assert g.difference(x, [before, before])["diff"] == .5
    assert projection_share(np.array([1., 0]), np.array([2., 0])) == .5
    assert wilson([1, 0])["lo"] < .5 < wilson([1, 0])["hi"]


def test_scorer():
    assert exact_match("4 * 300 = 1,200. So the answer is 1,200.", "1200") == 1
    assert exact_match("So the answer is 12.", "13") == 0


def test_token_classes():
    tokens = ["2", " +", " ", "3", " =", " ", "5", ".", " So", " the", " answer", " is", " ", "5", ".", "<|endoftext|>"]
    c = classify(tokens, True)
    assert c[0] == "num_operand" and c[4] == "eq" and c[6] == "num_result" and c[13] == "num_answer" and c[-1] == "eos"


def test_answer_parsing():
    assert parse_choices('{"answers": [{"item": 1, "choice": "a"}, {"item": 2, "choice": "B", "confidence": sixty}]}', 2) == ["A", "B"]
    assert parse_choices('{"answers": [{"item": 1, "choice": "A"}]}', 2) is None
    assert parse_label('{"label": "x", "description": "", "token_pattern": "z"}') is None
