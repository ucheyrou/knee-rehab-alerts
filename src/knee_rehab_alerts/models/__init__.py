"""Models. All share one tiny interface so the evaluation harness treats them alike:

``model.fit(train: Inputs, y, val: Inputs | None, y_val) -> model`` and
``model.predict_proba(x: Inputs) -> (n, 9)`` probabilities over the KneE-PAD labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_LABELS = 9


@dataclass
class Inputs:
    imu: np.ndarray  # (n, C_imu, L)
    emg: np.ndarray | None  # (n, C_emg, L) or None when EMG is switched off
    valid_len: np.ndarray  # (n,)

    @classmethod
    def from_built(cls, built, idx: np.ndarray, use_emg: bool = True) -> Inputs:
        return cls(
            imu=built.imu[idx],
            emg=built.emg[idx] if use_emg else None,
            valid_len=built.valid_len[idx],
        )

    def stacked(self) -> np.ndarray:
        """All channels in one array (n, C, L), for models that do not care about modality."""
        return self.imu if self.emg is None else np.concatenate([self.imu, self.emg], axis=1)

    def __len__(self) -> int:
        return self.imu.shape[0]


def scores_to_proba(scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Softmax of per-class scores, expanded to the 9 labels (absent classes get 0)."""
    z = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    out = np.zeros((scores.shape[0], N_LABELS))
    out[:, classes] = p
    return out
