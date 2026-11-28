import numpy as np
import pytest

from knee_rehab_alerts.signal import (
    AX,
    AY,
    AZ,
    GX,
    GY,
    GZ,
    emg_envelope,
    inclination,
    knee_angle,
    mirror_left,
    resample,
)


def _segment_at(angle_deg: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """Synthetic segment inclined by ``angle_deg`` in the sagittal plane, in the canonical frame."""
    a = np.radians(angle_deg)
    seg = np.zeros((6, a.size))
    seg[AX] = -np.cos(a)  # upward specific force projected on the distal axis
    seg[AZ] = np.sin(a)
    seg[GY] = -np.gradient(np.degrees(a)) * fs  # inclination rate is -gy
    return seg


def test_mirror_flips_lateral_acc_and_two_gyro_axes():
    seg = np.arange(6, dtype=float)[:, None] + 1.0
    m = mirror_left(seg)
    assert m[AY, 0] == -seg[AY, 0]
    assert m[GX, 0] == -seg[GX, 0] and m[GZ, 0] == -seg[GZ, 0]
    assert m[GY, 0] == seg[GY, 0] and m[AX, 0] == seg[AX, 0] and m[AZ, 0] == seg[AZ, 0]
    np.testing.assert_array_equal(mirror_left(m), seg)  # a reflection is its own inverse


def test_resample_kneepad_rates_to_brace_rates():
    imu = np.random.default_rng(0).normal(size=(6, 4000))  # 27 s at 148.148 Hz
    out = resample(imu, 4000 / 27, 100.0)
    assert out.shape == (6, 2700)


def test_envelope_follows_a_muscle_burst_and_is_causal():
    fs = 1000.0
    t = np.arange(0, 3.0, 1 / fs)
    rng = np.random.default_rng(1)
    emg = rng.normal(scale=0.01, size=t.size)
    burst = (t > 1.0) & (t < 2.0)
    emg[burst] += rng.normal(scale=0.2, size=burst.sum())
    env = emg_envelope(emg[None, :], fs=fs, fs_out=100.0)[0]
    assert env.shape == (300,)
    assert env[150] > 10 * env[50]  # active during the burst, quiet before
    # Causality: changing the future must not change the past.
    emg2 = emg.copy()
    emg2[2500:] += 1.0
    env2 = emg_envelope(emg2[None, :], fs=fs, fs_out=100.0)[0]
    np.testing.assert_allclose(env[:240], env2[:240])


@pytest.mark.parametrize("peak", [30.0, 90.0])
def test_knee_angle_recovers_a_known_flexion(peak):
    fs = 100.0
    t = np.arange(0, 4.0, 1 / fs)
    thigh_angle = peak / 2 * (1 - np.cos(2 * np.pi * t / 4.0))  # thigh tilts forward and back
    shank_angle = -0.2 * thigh_angle  # shank tilts slightly the other way
    k = knee_angle(_segment_at(thigh_angle), _segment_at(shank_angle), fs)
    np.testing.assert_allclose(k, thigh_angle - shank_angle, atol=1.0)


def test_inclination_is_drift_free_with_a_gyro_bias():
    seg = _segment_at(np.full(3000, 20.0))
    seg[GY] += 2.0  # a 2 deg/s gyro bias would drift by 60 deg in 30 s if integrated alone
    assert abs(inclination(seg)[-1] - 20.0) < 2.0
