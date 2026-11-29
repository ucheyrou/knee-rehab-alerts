"""Precompute what the demo needs to make errors *visible*, so the app stays torch-free.

1. ``reference.json``: what a correct repetition looks like, from the **training** subjects
   only (the demo's examples come from the held-out validation subjects):
   - squat and seated extension: median and interquartile band of the knee angle over a
     time-normalised repetition (0-100 %);
   - gait: interquartile ranges of the lowest and highest knee angle in a 6 s window
     (how straight the knee gets, how much it bends during swing).
2. ``examples_heat.npz``: for each demo example and each model (IMU + EMG, IMU only), an
   integrated-gradient map of *when* the model found its evidence (0-1 over time).

Usage: ``uv run python app/make_extras.py`` (after ``train_final`` and ``make_examples``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from knee_rehab_alerts.data.build import Built
from knee_rehab_alerts.evaluate import mask_to_exercise
from knee_rehab_alerts.explain import integrated_gradients
from knee_rehab_alerts.models import Inputs
from knee_rehab_alerts.models.cnn import CNNClassifier
from knee_rehab_alerts.signal import knee_angle

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
GRID = np.linspace(0.0, 1.0, 101)


def reference(built: Built, val_subjects: list[int]) -> dict:
    train = ~np.isin(built.subject, val_subjects)
    ref: dict = {}
    for name, label in (("squat", 0), ("extension", 3)):
        curves = []
        for i in np.flatnonzero(train & (built.label == label)):
            v = int(built.valid_len[i])
            k = knee_angle(built.imu[i, :6, :v], built.imu[i, 6:, :v])
            curves.append(np.interp(GRID, np.linspace(0, 1, v), k))
        c = np.array(curves)
        ref[name] = {
            "n": len(curves),
            "t": GRID.round(3).tolist(),
            "q25": np.percentile(c, 25, axis=0).round(2).tolist(),
            "median": np.median(c, axis=0).round(2).tolist(),
            "q75": np.percentile(c, 75, axis=0).round(2).tolist(),
        }
    lows, highs = [], []
    for i in np.flatnonzero(train & (built.label == 6)):
        v = int(built.valid_len[i])
        k = knee_angle(built.imu[i, :6, :v], built.imu[i, 6:, :v])
        lows.append(np.percentile(k, 2))
        highs.append(np.percentile(k, 98))
    ref["gait"] = {
        "n": len(lows),
        "min_q25": float(np.percentile(lows, 25)),
        "min_q75": float(np.percentile(lows, 75)),
        "max_q25": float(np.percentile(highs, 25)),
        "max_q75": float(np.percentile(highs, 75)),
    }
    return ref


def heat_maps(model: CNNClassifier, ex: dict, use_emg: bool) -> np.ndarray:
    """(n_examples, 600) attribution over time, normalised to [0, 1] on the valid part."""
    out = np.zeros((len(ex["label"]), ex["imu"].shape[-1]), dtype=np.float32)
    for i in range(len(ex["label"])):
        x = Inputs(
            ex["imu"][i : i + 1].astype(np.float32),
            ex["emg"][i : i + 1].astype(np.float32) if use_emg else None,
            ex["valid_len"][i : i + 1].astype(np.int64),
        )
        exercise = int(ex["label"][i]) // 3
        q = mask_to_exercise(model.predict_proba(x), np.array([exercise]))[0]
        a_imu, a_emg = integrated_gradients(model, x, int(q.argmax()))
        heat = np.abs(a_imu).sum(0) + (0 if a_emg is None else np.abs(a_emg).sum(0))
        v = int(ex["valid_len"][i])
        heat[v:] = 0
        # light smoothing (0.15 s) so the shading reads as regions, not spikes
        heat = np.convolve(heat, np.ones(15) / 15, mode="same")
        out[i] = heat / max(heat[:v].max(), 1e-9)
    return out


def main() -> None:
    built = Built.load(ROOT / "data/processed/kneepad_brace.npz")
    calib = json.loads((ROOT / "runs/final/cnn_brace/calibration.json").read_text())
    ref = reference(built, calib["val_subjects"])
    (APP / "reference.json").write_text(json.dumps(ref))

    ex = dict(np.load(APP / "examples.npz", allow_pickle=False))
    heat = {
        "heat_emg": heat_maps(CNNClassifier.load(ROOT / "runs/final/cnn_brace/model.pt"), ex, True),
        "heat_imu": heat_maps(
            CNNClassifier.load(ROOT / "runs/final/cnn_brace_noemg/model.pt"), ex, False
        ),
    }
    np.savez_compressed(
        APP / "examples_heat.npz", **{k: v.astype(np.float16) for k, v in heat.items()}
    )
    print(
        f"reference: squat n={ref['squat']['n']}, extension n={ref['extension']['n']}, "
        f"gait n={ref['gait']['n']} (training subjects only); "
        f"extension median min {min(ref['extension']['median']):.1f} deg; "
        f"gait full extension {ref['gait']['min_q25']:.1f}..{ref['gait']['min_q75']:.1f} deg, "
        f"peak flexion {ref['gait']['max_q25']:.1f}..{ref['gait']['max_q75']:.1f} deg"
    )


if __name__ == "__main__":
    main()
