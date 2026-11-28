"""External validation on PHYTMO: a different lab, different sensors, healthy volunteers.

The model never saw any of this data. Two things differ from KneE-PAD, and both are the
point of the test:

- **The people and the hardware**: 30 healthy volunteers aged 20-70, other IMUs, other
  placements, faster repetitions (~2 s instead of ~4 s).
- **The errors**: PHYTMO's wrong series are *other* mistakes ("sitting down on the chair",
  "supporting the weight with the hands", "moving out of the sagittal plane", "moving both
  legs"...). We can only ask a binary question: does ``p_error`` rise on wrong series?

PHYTMO has no EMG, so the IMU-only model is used. Its squat is a sit-to-stand to a chair
(KneE-PAD's squat), and its knee flexion-extension is performed seated (KneE-PAD's seated
extension). Series contain ~8-15 repetitions and no boundaries, hence
:func:`segment_repetitions`.

Usage: ``uv run python -m knee_rehab_alerts.external``
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import roc_auc_score

from knee_rehab_alerts.calibration import apply_temperature
from knee_rehab_alerts.data.build import fit_length
from knee_rehab_alerts.data.phytmo import load_recordings
from knee_rehab_alerts.evaluate import mask_to_exercise, p_error
from knee_rehab_alerts.models import Inputs
from knee_rehab_alerts.models.cnn import CNNClassifier
from knee_rehab_alerts.signal import knee_angle

# PHYTMO exercise -> (KneE-PAD exercise index, the knee event that marks a repetition)
MAPPING = {"squat": (0, "flexion_peak"), "knee_flex_ext": (1, "extension_trough")}


def segment_repetitions(
    angle: np.ndarray,
    fs: float = 100.0,
    event: str = "flexion_peak",
    prominence: float = 30.0,
    min_gap_s: float = 1.0,
    max_half_s: float = 3.0,
) -> list[tuple[int, int]]:
    """Split a series into repetitions around each flexion peak (or extension trough).

    A repetition runs from the rest position before the event to the rest position after
    it: the knee-angle minimum between two flexion peaks for a squat, the maximum between
    two extension troughs for a seated extension. ``prominence`` ignores small wobbles.
    """
    smooth = np.convolve(angle, np.ones(15) / 15, mode="same")
    signal = smooth if event == "flexion_peak" else -smooth
    peaks, _ = find_peaks(signal, prominence=prominence, distance=int(min_gap_s * fs))
    if peaks.size == 0:
        return []
    half = int(max_half_s * fs)
    bounds = [max(0, peaks[0] - half)]
    bounds += [a + int(np.argmin(signal[a:b])) for a, b in zip(peaks[:-1], peaks[1:], strict=True)]
    bounds.append(min(len(angle), peaks[-1] + half))
    # The first and last repetitions may start/end in the middle of a rest period: trim
    # them to the rest point (the lowest point of ``signal``) within ``max_half_s``.
    first = bounds[0] + int(np.argmin(signal[bounds[0] : peaks[0]]))
    last = peaks[-1] + int(np.argmin(signal[peaks[-1] : bounds[-1]]))
    bounds[0], bounds[-1] = first, last
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b - a > fs]


def main(model_dir: Path = Path("runs/final/cnn_brace_noemg")) -> None:
    calib = json.loads((model_dir / "calibration.json").read_text())
    model = CNNClassifier.load(model_dir / "model.pt")
    rows = []
    for rec in load_recordings(Path("data/raw/phytmo")):
        exercise, event = MAPPING[rec.exercise]
        reps = segment_repetitions(knee_angle(rec.imu[:6], rec.imu[6:]), rec.fs, event)
        if not reps:
            continue
        imu, lens = [], []
        for a, b in reps:
            x, valid = fit_length(rec.imu[:, a:b])
            imu.append(x)
            lens.append(valid)
        x = Inputs(np.stack(imu).astype(np.float32), None, np.asarray(lens))
        ex = np.full(len(reps), exercise)
        q = apply_temperature(mask_to_exercise(model.predict_proba(x), ex), calib["temperature"])
        pe = p_error(q, ex)
        for k, v in enumerate(pe):
            rows.append((rec.exercise, rec.subject, rec.leg, rec.series, rec.correct, k, v))

    out = {"n_repetitions": len(rows)}
    for name, (exercise, _) in MAPPING.items():
        r = [row for row in rows if row[0] == name]
        wrong = np.array([not row[4] for row in r])
        pe = np.array([row[6] for row in r])
        series = {}
        for row in r:
            series.setdefault(row[1:5], []).append(row[6])
        s_wrong = np.array([not key[3] for key in series])
        s_pe = np.array([np.mean(v) for v in series.values()])
        thr = calib["thresholds"][str(exercise)]
        out[name] = {
            "repetitions": len(r),
            "series": len(series),
            "auroc_repetition": float(roc_auc_score(wrong, pe)),
            "auroc_series_mean": float(roc_auc_score(s_wrong, s_pe)),
            "median_p_error_correct": float(np.median(pe[~wrong])),
            "median_p_error_wrong": float(np.median(pe[wrong])),
            "threshold": thr,
            "alert_rate_correct": float((pe[~wrong] >= thr).mean()),
            "alert_rate_wrong": float((pe[wrong] >= thr).mean()),
        }
    rows_path = Path("runs/external_phytmo_rows.npz")
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rows_path,
        exercise=np.array([r[0] for r in rows]),
        subject=np.array([r[1] for r in rows]),
        correct=np.array([r[4] for r in rows]),
        p_error=np.array([r[6] for r in rows]),
    )
    path = Path("reports/results/external_phytmo.json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
