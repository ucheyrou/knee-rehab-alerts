"""The last step: from calibrated probabilities to one short cue, at the right moment.

Two design rules:

1. **Few false alerts.** An unjustified alert is annoying, and an annoyed patient stops
   using the app, which costs more than a missed error. Thresholds are therefore chosen so
   that at most 10 % of correct repetitions trigger an alert
   (``calibration.threshold_for_specificity``), and borderline cases need confirmation over
   two consecutive repetitions before the app speaks.
2. **Say what to do, not what went wrong.** Cues point attention to the movement's effect
   (the floor, the chair, the foot) rather than to the body: an external focus of attention
   improves motor learning (Gokeler et al., 2019). No cue ever comments on the knee itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# One cue per error label (KneE-PAD labels 1, 2, 4, 5, 7, 8).
CUES: dict[int, str] = {
    1: "Push the floor away evenly with both feet.",
    2: "Keep both feet side by side, hip-width apart.",
    4: "Reach your toes forward until the leg is fully straight.",
    5: "Keep the chair under your thigh the whole time.",
    7: "Let each heel strike the floor with the leg straight.",
    8: "Swing each foot straight forward, along a line.",
}
CORRECT = {0: 0, 1: 3, 2: 6}  # exercise -> its "correct" label


@dataclass(frozen=True)
class Decision:
    alert: bool
    label: int  # most likely label within the exercise
    p_error: float
    cue: str | None


@dataclass
class AlertPolicy:
    """Per-exercise thresholds + a grey zone that needs two repetitions to confirm.

    ``thresholds`` maps exercise index (0 squat, 1 extension, 2 gait) to the alert threshold
    on ``p_error``. Between ``threshold - grey`` and ``threshold`` the repetition is
    "suspicious": an alert fires only if the previous one was suspicious for the same error.
    """

    thresholds: dict[int, float]
    grey: float = 0.15
    _pending: tuple[int, int] | None = field(default=None, repr=False)  # (exercise, label)

    def reset(self) -> None:
        self._pending = None

    def step(self, proba: np.ndarray, exercise: int) -> Decision:
        """Process one repetition. ``proba`` is restricted to the exercise and calibrated."""
        p_err = float(1.0 - proba[CORRECT[exercise]])
        errors = [CORRECT[exercise] + 1, CORRECT[exercise] + 2]
        label = int(max(errors, key=lambda k: proba[k])) if p_err > 0 else CORRECT[exercise]
        thr = self.thresholds[exercise]

        fire = False
        if p_err >= thr:
            fire = True
            self._pending = None
        elif p_err >= max(thr - self.grey, 0.5):  # suspicious only if an error is more likely
            fire = self._pending == (exercise, label)
            self._pending = None if fire else (exercise, label)
        else:
            self._pending = None
        if not fire:
            label = label if p_err >= 0.5 else CORRECT[exercise]
        return Decision(alert=fire, label=label, p_error=p_err, cue=CUES[label] if fire else None)
