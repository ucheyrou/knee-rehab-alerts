"""Reference models: B0 (class prior) and B3 (MiniRocket + ridge).

A score means nothing without references. B0 is the floor: any model that does not beat
it has learnt nothing (or has a bug). B3 is the strong, cheap reference of time-series
classification: if a neural network cannot beat it, the network is not worth its cost.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from knee_rehab_alerts.models import N_LABELS, Inputs, scores_to_proba


class Prior:
    """B0: always predict the training class frequencies.

    Combined with the known-exercise mask, it predicts the most frequent label of the
    current exercise, which is "correct" for squats and extensions.
    """

    def fit(self, train: Inputs, y: np.ndarray, val=None, y_val=None) -> Prior:
        self.p_ = np.bincount(y, minlength=N_LABELS) / len(y)
        return self

    def predict_proba(self, x: Inputs) -> np.ndarray:
        return np.tile(self.p_, (len(x), 1))


class ChannelScaler:
    """Per-channel standardisation, fitted on the training set only.

    Gyroscopes are in hundreds of deg/s, accelerometers around 1 g and EMG around 0-1:
    without rescaling, any model summing channels would only hear the gyroscopes. The mean
    and standard deviation come from the training subjects alone: computing them on all the
    data would let the test set shape the inputs, a quiet form of leakage.
    """

    def fit(self, x: np.ndarray) -> ChannelScaler:
        self.mean_ = x.mean(axis=(0, 2), keepdims=True)
        self.std_ = x.std(axis=(0, 2), keepdims=True) + 1e-6
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.std_).astype(np.float32)


class MiniRocketRidge:
    """B3: MiniRocket features + ridge classifier (Dempster et al., 2021).

    MiniRocket convolves each series with ~10 000 fixed, random-but-structured kernels and
    keeps, for each, the proportion of positive values (PPV). Nothing is learnt in the
    convolutions; only a linear ridge classifier is trained on top. That is why it is fast
    and hard to overfit, and why it is the standard reference in time-series classification.
    The kernel biases are drawn from training examples, hence a refit in every fold.
    """

    def __init__(self, n_kernels: int = 10_000, seed: int = 0, n_jobs: int = -1):
        self.n_kernels, self.seed, self.n_jobs = n_kernels, seed, n_jobs

    def fit(self, train: Inputs, y: np.ndarray, val=None, y_val=None) -> MiniRocketRidge:
        from aeon.transformations.collection.convolution_based import MiniRocket

        x = train.stacked()
        self.scaler_ = ChannelScaler().fit(x)
        self.rocket_ = MiniRocket(
            n_kernels=self.n_kernels, n_jobs=self.n_jobs, random_state=self.seed
        )
        feats = self.rocket_.fit_transform(self.scaler_.transform(x))
        self.clf_ = make_pipeline(
            StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-1, 4, 11))
        )
        self.clf_.fit(feats, y)
        return self

    def predict_proba(self, x: Inputs) -> np.ndarray:
        feats = self.rocket_.transform(self.scaler_.transform(x.stacked()))
        scores = self.clf_.decision_function(feats)
        return scores_to_proba(scores, self.clf_.classes_)
