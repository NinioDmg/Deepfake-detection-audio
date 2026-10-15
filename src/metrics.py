"""Metryki oceny detektora."""

import numpy as np
from sklearn.metrics import roc_curve


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> tuple[float, float]:
    """Zwraca EER i próg, przy którym FAR = FRR (wyższy wynik = nagranie bardziej prawdziwe)."""
    labels = np.concatenate([np.ones(len(bonafide_scores)), np.zeros(len(spoof_scores))])
    scores = np.concatenate([bonafide_scores, spoof_scores])
    # dla klasy pozytywnej "prawdziwe": fpr = fałszywe uznane za prawdziwe (FAR), tpr = prawdziwe zaakceptowane
    far, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    frr = 1 - tpr
    i = np.argmin(np.abs(far - frr))
    eer = (far[i] + frr[i]) / 2
    return float(eer), float(thresholds[i])
