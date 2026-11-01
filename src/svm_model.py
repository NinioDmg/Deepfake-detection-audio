"""Klasyfikator okien z podrozdziału 3.5: standaryzacja cech, SVM z jądrem RBF i głosowanie okien."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(C: float, gamma: float, cache_mb: int = 1000) -> Pipeline:
    """Standaryzacja cech i SVM z jądrem RBF; rzadsza klasa (prawdziwe) dostaje większą wagę."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", cache_size=cache_mb)),
    ])


def recording_scores(files: pd.Series, is_fake: np.ndarray) -> pd.Series:
    """Udział okien uznanych za fałszywe w każdym nagraniu, czyli wynik głosowania większościowego."""
    votes = pd.DataFrame({"file": np.asarray(files), "fake": np.asarray(is_fake)})
    return votes.groupby("file")["fake"].mean()
