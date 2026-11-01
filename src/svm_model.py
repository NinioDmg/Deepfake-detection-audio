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


def combine_recording_scores(
    files: pd.Series,
    window_votes: pd.Series,
    short_votes: pd.Series,
    no_decision: float = 0.5,
) -> pd.DataFrame:
    """Wynik każdego nagrania: głosowanie okien 1 s, a gdy ich nie ma, decyzja krótkiego nagrania albo 0,5."""
    rows = []
    for file in files:
        if file in window_votes.index:
            rows.append({"file": file, "score": window_votes[file], "source": "okna"})
        elif file in short_votes.index:
            rows.append({"file": file, "score": short_votes[file], "source": "krotkie"})
        else:
            # w nagraniu nie ma żadnego fragmentu dźwięcznego
            rows.append({"file": file, "score": no_decision, "source": "brak"})
    return pd.DataFrame(rows).set_index("file")
