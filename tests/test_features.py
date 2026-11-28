import numpy as np
import pytest

from knee_rehab_alerts.features import FEATURE_GROUPS, FEATURE_NAMES, extract_features

FS = 100.0
LENGTH = 600


def _segment(angle_deg: np.ndarray, fs: float = FS) -> np.ndarray:
    """6-channel segment inclined by ``angle_deg`` (canonical frame: ax=-cos a, az=sin a)."""
    a = np.radians(angle_deg)
    seg = np.zeros((6, a.size))
    seg[0] = -np.cos(a)
    seg[2] = np.sin(a)
    seg[4] = -np.gradient(angle_deg) * fs  # gy = -d(angle)/dt
    return seg


def _flexion_example(duration_s: float = 4.0, peak: float = 90.0):
    """Knee flexing 0 -> peak -> 0 deg over ``duration_s``, thigh vertical, padded to 600."""
    n = round(duration_s * FS)
    t = np.arange(n) / FS
    knee = peak / 2 * (1 - np.cos(2 * np.pi * t / duration_s))
    thigh = _segment(np.zeros(n))
    shank = _segment(-knee)  # knee = incl(thigh) - incl(shank)
    imu = np.concatenate([thigh, shank])
    emg = np.stack([0.5 + 0.4 * np.sin(np.pi * t / duration_s), 0.2 + 0 * t])
    pad = ((0, 0), (0, LENGTH - n))
    return np.pad(imu, pad, mode="edge"), np.pad(emg, pad, mode="edge"), n


def test_flexion_cycle_knee_features():
    imu, emg, n = _flexion_example()
    df = extract_features(imu[None], emg[None], np.array([n]))
    row = df.iloc[0]
    assert row["duration_s"] == pytest.approx(4.0)
    assert row["knee_max"] == pytest.approx(90.0, abs=3)
    assert row["knee_min"] == pytest.approx(0.0, abs=3)
    assert row["knee_range"] == pytest.approx(90.0, abs=5)
    assert row["knee_tmax_frac"] == pytest.approx(0.5, abs=0.03)
    assert row["knee_vel_flex_peak"] > 30 > -30 > row["knee_vel_ext_peak"]
    assert row["knee_vel_reversals"] == 1
    assert row["thigh_incl_range"] == pytest.approx(0.0, abs=1e-6)
    assert row["emg_coactivation"] == pytest.approx(
        row["quad_mean"] / (row["quad_mean"] + 0.2), abs=1e-3
    )


def test_padding_does_not_change_features_except_duration():
    imu, emg, n = _flexion_example()
    rng = np.random.default_rng(0)
    imu_g, emg_g = imu.copy(), emg.copy()
    imu_g[:, n:] = rng.normal(0, 50, imu_g[:, n:].shape)
    emg_g[:, n:] = rng.normal(0, 50, emg_g[:, n:].shape)
    a = extract_features(imu[None], emg[None], np.array([n]))
    b = extract_features(imu_g[None], emg_g[None], np.array([n]))
    cols = [c for c in a.columns if c != "duration_s"]
    np.testing.assert_array_equal(a[cols].to_numpy(), b[cols].to_numpy())
    # And the duration is what moves when the valid length does.
    c = extract_features(imu[None], emg[None], np.array([n - 100]))
    assert c["duration_s"].iloc[0] == pytest.approx(3.0)


def test_shape_columns_and_groups_are_stable():
    imu, emg, n = _flexion_example()
    batch_imu = np.stack([imu, imu, imu])
    batch_emg = np.stack([emg, emg, emg])
    df = extract_features(batch_imu, batch_emg, np.array([n, n - 50, n - 100]))
    assert df.shape == (3, len(FEATURE_NAMES))
    assert list(df.columns) == FEATURE_NAMES
    assert 30 <= len(FEATURE_NAMES) <= 45
    grouped = [c for cols in FEATURE_GROUPS.values() for c in cols]
    assert sorted(grouped) == sorted(set(grouped)) == sorted(df.columns)
    assert df.dtypes.eq(np.float64).all()
    # Pure per example: a row does not depend on its batch neighbours.
    alone = extract_features(imu[None], emg[None], np.array([n]))
    np.testing.assert_array_equal(alone.to_numpy()[0], df.to_numpy()[0])


def test_still_example_has_no_nan():
    n = 250
    still = np.concatenate([_segment(np.zeros(n)), _segment(np.zeros(n))])
    imu = np.pad(still, ((0, 0), (0, LENGTH - n)), mode="edge")
    emg = np.zeros((2, LENGTH))
    df = extract_features(imu[None], emg[None], np.array([n]))
    assert not df.isna().any().any()
    assert np.isfinite(df.to_numpy()).all()
    assert df["knee_range"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert df["knee_vel_reversals"].iloc[0] == 0


def test_very_short_valid_length_does_not_crash():
    imu, emg, _ = _flexion_example()
    df = extract_features(imu[None], emg[None], np.array([1]))
    assert np.isfinite(df.to_numpy()).all()
