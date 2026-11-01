import numpy as np
import pandas as pd
import pytest

from src.svm_model import build_model, combine_recording_scores, recording_scores


def test_recording_scores_is_share_of_fake_windows() -> None:
    files = pd.Series(["a", "a", "b", "b", "b"])
    is_fake = np.array([True, False, True, True, False])

    scores = recording_scores(files, is_fake)

    assert scores["a"] == 0.5
    assert scores["b"] == pytest.approx(2 / 3)


def test_model_separates_simple_classes() -> None:
    rng = np.random.default_rng(0)
    real = rng.normal(0, 1, size=(100, 11))
    fake = rng.normal(3, 1, size=(100, 11))
    X = np.vstack([real, fake])
    y = np.array([False] * 100 + [True] * 100)

    model = build_model(C=1, gamma=0.1)
    model.fit(X, y)

    assert (model.predict(X) == y).mean() > 0.95
    # wynik dodatni oznacza okno fałszywe
    assert model.decision_function(fake).mean() > 0 > model.decision_function(real).mean()


def test_combine_recording_scores_falls_back_to_short_and_no_decision() -> None:
    window_votes = pd.Series({"a": 0.25})
    short_votes = pd.Series({"b": 1.0})

    combined = combine_recording_scores(pd.Series(["a", "b", "c"]), window_votes, short_votes)

    assert list(combined["score"]) == [0.25, 1.0, 0.5]
    assert list(combined["source"]) == ["okna", "krotkie", "brak"]
