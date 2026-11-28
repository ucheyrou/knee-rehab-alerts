"""Models on handcrafted features: B1 (readable rules) and B2 (gradient boosting).

B1 answers "how far do simple, readable rules go?". Instead of thresholds tuned by eye
(which, tuned while looking at the results, would quietly overfit the test set), each
exercise gets a depth-2 decision tree on four clinical features. The tree *is* a set of
rules a physiotherapist can read and argue with: see :meth:`Rules.describe`.

B2 is the classical machine-learning approach: ~35 features, and a gradient-boosted tree
ensemble that combines them. Its feature importances say which signals carry the
information, which a neural network will not tell us so directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

from knee_rehab_alerts.features import FEATURE_GROUPS, extract_features
from knee_rehab_alerts.models import N_LABELS, Inputs

RULE_FEATURES = ["knee_min", "knee_range", "thigh_gx_range", "quad_max"]


def features_of(x: Inputs) -> pd.DataFrame:
    """Feature table; EMG columns are dropped when the EMG is switched off (ablation)."""
    emg = x.emg if x.emg is not None else np.zeros((len(x), 2, x.imu.shape[2]), np.float32)
    df = extract_features(x.imu, emg, x.valid_len)
    return df.drop(columns=FEATURE_GROUPS["emg"]) if x.emg is None else df


class Rules:
    """B1: one depth-2 decision tree per exercise, on four readable features."""

    def __init__(self, max_depth: int = 2):
        self.max_depth = max_depth

    def fit(self, train: Inputs, y: np.ndarray, val=None, y_val=None) -> Rules:
        df = features_of(train)
        self.columns_ = [c for c in RULE_FEATURES if c in df.columns]
        self.trees_ = {}
        for e in range(3):
            m = y // 3 == e
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, class_weight="balanced", random_state=0
            )
            self.trees_[e] = tree.fit(df.loc[m, self.columns_], y[m])
        return self

    def predict_proba(self, x: Inputs) -> np.ndarray:
        """Each tree scores its own exercise's labels; the evaluation mask picks the right one."""
        df = features_of(x)[self.columns_]
        out = np.zeros((len(x), N_LABELS))
        for tree in self.trees_.values():
            out[:, tree.classes_] = tree.predict_proba(df)
        return out

    def describe(self) -> str:
        return "\n".join(
            f"--- {name}\n{export_text(self.trees_[e], feature_names=self.columns_)}"
            for e, name in enumerate(("squat", "extension", "gait"))
        )


class FeaturesGB:
    """B2: histogram gradient boosting on all handcrafted features.

    Hyper-parameters are fixed and conservative (shallow trees, small learning rate, L2):
    with 31 subjects there is not enough data to tune them without overfitting the tuning.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, train: Inputs, y: np.ndarray, val=None, y_val=None) -> FeaturesGB:
        df = features_of(train)
        self.columns_ = list(df.columns)
        self.clf_ = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=self.seed,
        ).fit(df, y)
        return self

    def predict_proba(self, x: Inputs) -> np.ndarray:
        out = np.zeros((len(x), N_LABELS))
        out[:, self.clf_.classes_] = self.clf_.predict_proba(features_of(x)[self.columns_])
        return out
