"""Train the deployable model on every KneE-PAD subject, then calibrate it.

Cross-validation *measures* how well the recipe generalises; this script *applies* the
recipe once more on all the data, to get the model we ship. Four subjects are still held
out, because early stopping, the temperature and the alert thresholds need people the
network has not trained on.

Usage::

    uv run python -m knee_rehab_alerts.train_final             # IMU + EMG
    uv run python -m knee_rehab_alerts.train_final --no-emg    # IMU only (for PHYTMO)

Writes ``runs/final/<name>/model.pt`` and ``calibration.json`` (temperature, thresholds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from knee_rehab_alerts.calibration import (
    apply_temperature,
    fit_temperature,
    threshold_for_specificity,
)
from knee_rehab_alerts.data.build import Built
from knee_rehab_alerts.evaluate import mask_to_exercise, p_error
from knee_rehab_alerts.models import Inputs
from knee_rehab_alerts.models.cnn import CNNClassifier

VAL_SUBJECTS = (3, 11, 19, 27)  # fixed and documented; two of them have a ligament injury


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--view", default="brace")
    parser.add_argument("--no-emg", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--specificity-target", type=float, default=0.9)
    args = parser.parse_args()
    use_emg = not args.no_emg
    name = f"cnn_{args.view}" + ("" if use_emg else "_noemg")
    out = Path("runs/final") / name
    out.mkdir(parents=True, exist_ok=True)

    built = Built.load(Path("data/processed") / f"kneepad_{args.view}.npz")
    is_val = np.isin(built.subject, VAL_SUBJECTS)
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    y_val = built.label[va]

    model = CNNClassifier(seed=args.seed).fit(
        Inputs.from_built(built, tr, use_emg),
        built.label[tr],
        Inputs.from_built(built, va, use_emg),
        y_val,
    )
    q = mask_to_exercise(model.predict_proba(Inputs.from_built(built, va, use_emg)), y_val // 3)
    temperature = fit_temperature(q, y_val)
    pe = p_error(apply_temperature(q, temperature), y_val // 3)
    thresholds = {
        str(e): threshold_for_specificity(
            pe[y_val // 3 == e],
            ~np.isin(y_val[y_val // 3 == e], [0, 3, 6]),
            args.specificity_target,
        )
        for e in range(3)
    }
    model.save(out / "model.pt")
    calib = {
        "temperature": temperature,
        "thresholds": thresholds,
        "specificity_target": args.specificity_target,
        "val_subjects": list(VAL_SUBJECTS),
        "best_val_macro_f1": model.best_val_f1_,
        "epochs_run": len(model.history_),
        "n_parameters": model.n_parameters(),
        "imu_channels": built.imu_channels,
        "emg_channels": built.emg_channels if use_emg else [],
    }
    (out / "calibration.json").write_text(json.dumps(calib, indent=1))
    print(
        f"{name}: val macro-F1 {model.best_val_f1_:.3f}, T={temperature:.2f}, "
        f"thresholds {thresholds} -> {out}"
    )


if __name__ == "__main__":
    main()
