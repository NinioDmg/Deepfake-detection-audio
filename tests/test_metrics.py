import numpy as np
import pytest

from src.metrics import compute_eer, eer_percent_fake_scores


def test_perfect_separation() -> None:
    eer, _ = compute_eer(np.array([0.8, 0.9]), np.array([0.1, 0.2]))

    assert eer == 0.0


def test_known_eer() -> None:
    # przy progu 0,6: odrzucone 1 z 4 prawdziwych (0,1) i przyjęte 1 z 4 fałszywych (0,9)
    bonafide = np.array([0.1, 0.6, 0.7, 0.8])
    spoof = np.array([0.2, 0.3, 0.4, 0.9])

    eer, threshold = compute_eer(bonafide, spoof)

    assert eer == pytest.approx(0.25)
    assert threshold == pytest.approx(0.6)


def test_random_scores() -> None:
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(rng.random(10000), rng.random(10000))

    assert eer == pytest.approx(0.5, abs=0.02)


def test_eer_percent_fake_scores_uses_opposite_direction() -> None:
    # wyższy wynik oznacza podróbkę, więc to rozdzielenie jest idealne
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    is_fake = np.array([False, False, True, True])

    assert eer_percent_fake_scores(scores, is_fake) == 0.0
