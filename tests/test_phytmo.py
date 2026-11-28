"""Tests for the PHYTMO loader on a tiny synthetic dataset (no network, no real data needed)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from knee_rehab_alerts.data.phytmo import (
    PhytmoRecording,
    assert_canonical_frame,
    load_recordings,
    to_canonical,
    verify_frame,
)

HEADER = [
    "Time (s)",
    "Gyroscope X (deg/s)",
    "Gyroscope Y (deg/s)",
    "Gyroscope Z (deg/s)",
    "Accelerometer X (g)",
    "Accelerometer Y (g)",
    "Accelerometer Z (g)",
    "Magnetometer X (uT)",
    "Magnetometer Y (uT)",
    "Magnetometer Z (uT)",
]
FS = 100.0


def _synthetic_series(n: int = 1500, thigh_amp: float = 70.0, shank_amp: float = 40.0):
    """Raw-frame thigh/shank signals of a slow sit-to-stand-like motion (period 5 s).

    Inclination (canonical definition atan2(az, -ax)) of the thigh goes 0 -> +thigh_amp deg and
    of the shank 0 -> -shank_amp deg (shank tilts the other way), so the knee flexes.
    """
    t = np.arange(n) / FS
    phase = 0.5 * (1 - np.cos(2 * np.pi * t / 5.0))  # 0..1
    out = []
    for amp in (thigh_amp, -shank_amp):
        incl = np.radians(amp * phase)
        # Canonical: ax = -cos(incl), az = sin(incl); gy = -d incl/dt (deg/s). Raw = canonical
        # with signs (-1, -1, +1) on both acc and gyro.
        ax_c, az_c = -np.cos(incl), np.sin(incl)
        gy_c = -np.degrees(np.gradient(incl)) * FS
        raw = np.zeros((n, 10))
        raw[:, 0] = t
        raw[:, 4] = -ax_c  # raw acc X
        raw[:, 5] = 0.1  # raw acc Y (distinct constant to track mirroring)
        raw[:, 6] = az_c  # raw acc Z
        raw[:, 1] = 5.0  # raw gyro X
        raw[:, 2] = -gy_c  # raw gyro Y
        raw[:, 3] = 7.0  # raw gyro Z
        out.append(raw)
    return out


def _write(root: Path, group: str, sensor: str, name: str, raw: np.ndarray) -> None:
    folder = root / "inertial" / "lower" / group / sensor
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw, columns=HEADER).to_csv(folder / name, index=False)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    thigh, shank = _synthetic_series()
    # Squat (no leg letter) on both legs, wrong flag, series 2: shank file one row longer
    # to check that the loader aligns by index and crops.
    for side in "LR":
        _write(tmp_path, "A", f"{side}thigh", "A01SQT1_2.csv", thigh)
        _write(tmp_path, "A", f"{side}shin", "A01SQT1_2.csv", np.vstack([shank, shank[-1:]]))
    # KFE right leg, correct, series 1; plus the resting other leg and a non-selected exercise.
    _write(tmp_path, "B", "Rthigh", "B03KFER0_1.csv", thigh)
    _write(tmp_path, "B", "Rshin", "B03KFER0_1.csv", shank)
    _write(tmp_path, "B", "Lthigh", "B03KFER0_1.csv", thigh)
    _write(tmp_path, "B", "Lshin", "B03KFER0_1.csv", shank)
    _write(tmp_path, "B", "Rthigh", "B03HAAR0_1.csv", thigh)
    _write(tmp_path, "B", "Rshin", "B03HAAR0_1.csv", shank)
    return tmp_path


def test_load_shapes_and_metadata(dataset: Path) -> None:
    recs = load_recordings(dataset)
    assert len(recs) == 3  # squat x 2 legs + KFE right only (HAA ignored, resting leg ignored)
    for r in recs:
        assert isinstance(r, PhytmoRecording)
        assert r.imu.dtype == np.float32
        assert r.imu.shape == (12, 1500)
        assert r.fs == 100.0
    squats = [r for r in recs if r.exercise == "squat"]
    assert {r.leg for r in squats} == {"left", "right"}
    assert all(not r.correct and r.series == 2 and r.subject == "A01" for r in squats)
    (kfe,) = [r for r in recs if r.exercise == "knee_flex_ext"]
    assert kfe.leg == "right" and kfe.correct and kfe.age_group == "B" and kfe.subject == "B03"


def test_right_leg_canonical_mapping(dataset: Path) -> None:
    right = next(r for r in load_recordings(dataset) if r.exercise == "squat" and r.leg == "right")
    thigh = right.imu[:6]
    assert thigh[0, 0] == pytest.approx(-1.0, abs=1e-4)  # standing: ax = -1 g
    np.testing.assert_allclose(thigh[1], -0.1, atol=1e-6)  # ay = -raw Y
    np.testing.assert_allclose(thigh[3], -5.0, atol=1e-6)  # gx = -raw gX
    np.testing.assert_allclose(thigh[5], 7.0, atol=1e-5)  # gz = +raw gZ


def test_left_leg_is_mirrored(dataset: Path) -> None:
    recs = {r.leg: r for r in load_recordings(dataset) if r.exercise == "squat"}
    right, left = recs["right"].imu, recs["left"].imu
    # Same raw data on both sides: ax, az, gy identical; ay, gx, gz sign-flipped for the left leg.
    for seg in (slice(0, 6), slice(6, 12)):
        r, lft = right[seg], left[seg]
        for ch in (0, 2, 4):
            np.testing.assert_allclose(lft[ch], r[ch], atol=1e-6)
        for ch in (1, 3, 5):
            np.testing.assert_allclose(lft[ch], -r[ch], atol=1e-6)


def test_to_canonical_does_not_mutate_input() -> None:
    raw = np.ones((6, 4), dtype=np.float32)
    out = to_canonical(raw, left=True)
    assert (raw == 1).all() and out.shape == raw.shape and out.dtype == np.float32


def test_frame_verification_on_synthetic_squat(dataset: Path) -> None:
    recs = load_recordings(dataset)
    checks = verify_frame(recs[0])
    assert checks["ax_vertical_thigh"] == pytest.approx(-1.0, abs=0.05)
    assert checks["corr_dincl_gy_thigh"] > 0.95
    assert checks["corr_dincl_gy_shank"] > 0.95
    assert checks["corr_kneerate"] > 0.95
    assert checks["knee_flex_max"] > 80.0  # 70 + 40 deg of relative thigh/shank angle
    assert_canonical_frame(recs)


def test_missing_shin_file_is_skipped(tmp_path: Path) -> None:
    thigh, _ = _synthetic_series(n=200)
    _write(tmp_path, "A", "Rthigh", "A01SQT0_1.csv", thigh)
    assert load_recordings(tmp_path) == []


def test_recordings_with_nan_are_skipped(tmp_path: Path) -> None:
    thigh, shank = _synthetic_series(n=200)
    shank[50:80, 4] = np.nan  # corrupted export, as found in C02 left shank
    _write(tmp_path, "A", "Rthigh", "A01SQT0_1.csv", thigh)
    _write(tmp_path, "A", "Rshin", "A01SQT0_1.csv", shank)
    assert load_recordings(tmp_path) == []
