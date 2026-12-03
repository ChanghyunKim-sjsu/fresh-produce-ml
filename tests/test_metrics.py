import numpy as np
import pandas as pd

from freshml import metrics
from freshml.data import FRESHNESS, PRODUCE
from freshml.shelf_life import DAYS_SINCE_HARVEST, shelf_life


def test_reliability_is_zero_when_confidence_matches_accuracy():
    truth = np.array([0, 0, 0, 1])
    probs = np.tile([0.75, 0.25], (4, 1))
    assert metrics.reliability(truth, probs)["ece"] == 0.0


def test_temperature_cools_an_overconfident_model():
    rng = np.random.default_rng(0)
    truth = rng.integers(3, size=300)
    guess = np.where(rng.random(300) < 0.6, truth, (truth + 1) % 3)
    logits = np.eye(3)[guess] * 10
    temperature = metrics.fit_temperature(logits, truth)
    assert temperature > 1
    confidence = metrics.probabilities(logits, temperature).max(axis=1).mean()
    assert abs(confidence - (guess == truth).mean()) < 0.02


def test_choose_threshold_takes_the_lowest_that_reaches_the_target():
    truth = np.array([0, 0, 1, 0])
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.55, 0.45]])
    curve = metrics.coverage_curve(truth, probs)
    assert metrics.choose_threshold(curve, target=1.0) == 0.61
    assert metrics.choose_threshold(curve, target=1.01) is None


def test_group_bootstrap_brackets_a_perfect_score():
    truth = np.array([0, 1, 2] * 6)
    interval = metrics.group_bootstrap(truth, truth, np.repeat(np.arange(3), 6), 3, rounds=50)
    assert interval == {"low": 1.0, "high": 1.0, "groups": 3}


def test_shelf_life_lookup_covers_every_class():
    for produce in PRODUCE:
        for stage in FRESHNESS:
            result = shelf_life(produce, stage)
            assert 0 <= result["days_remaining"][0] <= result["days_remaining"][1]
    assert shelf_life("banana", "fresh")["days_remaining"] == (3, 6)
    assert shelf_life("banana", "rotten")["days_remaining"] == (0, 0)


def test_shelf_life_table_matches_the_split_files():
    split = pd.read_csv("data/splits/session.csv")
    for path, produce, stage in zip(split.path, split.produce, split.freshness):
        low, high = DAYS_SINCE_HARVEST[produce][stage]
        assert path.split("/")[0].replace(" ", "").endswith(f"({low}-{high})")
