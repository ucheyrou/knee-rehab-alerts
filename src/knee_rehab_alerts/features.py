"""Hand-crafted features for the classical (tabular) models.

Each example (one repetition of an exercise) is summarised by ~35 interpretable numbers
computed from the brace signals: thigh IMU, shank IMU and two EMG envelopes.

**Leak-free by construction.** :func:`extract_features` is *pure per example*: every value is
computed from that example's own valid samples ``[:, :valid_len[i]]`` and nothing else. There
is no global normalisation, no fitted statistic, no look at the labels and no statistic across
examples, so the features of an example are identical whatever split (random, subject-wise,
leave-one-subject-out) the example ends up in. Edge padding never reaches a feature, except
through ``duration_s`` (which *is* the valid length).

Feature table
-------------
==========================  =======  ==============================================================
column                      unit     meaning
==========================  =======  ==============================================================
duration_s                  s        valid_len / fs
knee_min / knee_max         deg      extremes of the knee flexion angle (0 = straight, + = flexed)
knee_range / knee_mean      deg      max - min, and mean over the repetition
knee_start / knee_end       deg      mean of the first / last 0.3 s
knee_tmax_frac              -        time of the knee maximum, as a fraction of the duration
knee_vel_flex_peak          deg/s    max of the smoothed knee angular velocity (flexion)
knee_vel_ext_peak           deg/s    min of the smoothed knee angular velocity (extension, < 0)
knee_vel_reversals          count    smoothness: velocity sign changes outside a +-10 deg/s dead
                                     band (1 clean flex-extend cycle gives ~1; more = hesitation,
                                     jerky movement)
thigh_incl_*, shank_incl_*  deg      min / max / range of the segment sagittal inclination
*_gx_range, *_gx_std        deg/s    rotation about the segment axis (X): out-of-sagittal-plane
*_gz_range, *_gz_std        deg/s    rotation about the skin normal (Z): hip ab/adduction,
                                     circumduction, foot swing sideways (thigh_*, shank_*)
thigh_ay_range              g        medio-lateral acceleration range of the thigh
thigh_acc_mag_std,          g        std of the accelerometer norm (impacts, jerkiness)
shank_acc_mag_std
quad_mean, ham_mean         norm.    mean EMG envelope (the integral per second of the envelope,
                                     so no separate "integral" column), quadriceps / hamstrings
quad_max, ham_max           norm.    peak of the EMG envelope
quad_tmax_frac,             -        time of the EMG peak, as a fraction of the duration
ham_tmax_frac
emg_coactivation            -        quad_mean / (quad_mean + ham_mean + 1e-6)
==========================  =======  ==============================================================

Smoothness uses the number of velocity reversals rather than the log dimensionless jerk: it
is bounded, needs no numerical double differentiation of a noisy angle and reads directly
as "how many times did the patient hesitate".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from knee_rehab_alerts.signal import AX, AY, AZ, GX, GZ, inclination, knee_angle

EDGE_S = 0.3  # window for the "start" / "end" knee angle
SMOOTH_N = 5  # moving-average length (samples) applied to the knee velocity
REVERSAL_DEADBAND = 10.0  # deg/s: slower than this is "stopped", not a direction

FEATURE_GROUPS: dict[str, list[str]] = {
    "timing": ["duration_s"],
    "knee": [
        "knee_min",
        "knee_max",
        "knee_range",
        "knee_mean",
        "knee_start",
        "knee_end",
        "knee_tmax_frac",
        "knee_vel_flex_peak",
        "knee_vel_ext_peak",
        "knee_vel_reversals",
    ],
    "inclination": [
        "thigh_incl_min",
        "thigh_incl_max",
        "thigh_incl_range",
        "shank_incl_min",
        "shank_incl_max",
        "shank_incl_range",
    ],
    "compensation": [
        "thigh_gx_range",
        "thigh_gx_std",
        "thigh_gz_range",
        "thigh_gz_std",
        "shank_gx_range",
        "shank_gx_std",
        "shank_gz_range",
        "shank_gz_std",
        "thigh_ay_range",
    ],
    "acc_magnitude": ["thigh_acc_mag_std", "shank_acc_mag_std"],
    "emg": [
        "quad_mean",
        "quad_max",
        "quad_tmax_frac",
        "ham_mean",
        "ham_max",
        "ham_tmax_frac",
        "emg_coactivation",
    ],
}
FEATURE_NAMES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average of length ``n``, edge-padded so the output keeps ``len(x)``."""
    if n <= 1 or x.size < 2:
        return x
    left = n // 2
    padded = np.pad(x, (left, n - 1 - left), mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def _tmax_frac(x: np.ndarray) -> float:
    """Position of the maximum as a fraction of the duration, in [0, 1]."""
    return float(np.argmax(x)) / max(x.size - 1, 1)


def _reversals(velocity: np.ndarray, deadband: float) -> int:
    """Number of direction changes of ``velocity``, ignoring samples inside the dead band."""
    sign = np.sign(velocity[np.abs(velocity) > deadband])
    return int(np.count_nonzero(sign[1:] != sign[:-1]))


def _range_std(x: np.ndarray) -> tuple[float, float]:
    return float(x.max() - x.min()), float(x.std())


def _one(imu: np.ndarray, emg: np.ndarray, n: int, fs: float) -> list[float]:
    """Features of one example, already cut to its ``n`` valid samples."""
    thigh, shank = imu[:6, :n], imu[6:12, :n]
    out: list[float] = [n / fs]

    # Knee angle and its derivatives.
    knee = knee_angle(thigh, shank, fs)
    edge = min(n, max(1, round(EDGE_S * fs)))
    vel = _moving_average(np.gradient(knee) * fs if n > 1 else np.zeros(n), SMOOTH_N)
    out += [
        knee.min(),
        knee.max(),
        knee.max() - knee.min(),
        knee.mean(),
        knee[:edge].mean(),
        knee[-edge:].mean(),
        _tmax_frac(knee),
        vel.max(),
        vel.min(),
        _reversals(vel, REVERSAL_DEADBAND),
    ]

    # Segment inclinations.
    for seg in (thigh, shank):
        incl = inclination(seg, fs)
        out += [incl.min(), incl.max(), incl.max() - incl.min()]

    # Out-of-sagittal-plane compensation proxies.
    for seg in (thigh, shank):
        for ch in (GX, GZ):
            out += list(_range_std(seg[ch]))
    out.append(float(np.ptp(thigh[AY])))

    # Accelerometer magnitude variability.
    for seg in (thigh, shank):
        out.append(np.linalg.norm(seg[[AX, AY, AZ]], axis=0).std())

    # EMG: quadriceps then hamstrings.
    quad, ham = emg[0, :n], emg[1, :n]
    out += [quad.mean(), quad.max(), _tmax_frac(quad)]
    out += [ham.mean(), ham.max(), _tmax_frac(ham)]
    out.append(quad.mean() / (quad.mean() + ham.mean() + 1e-6))
    return [float(v) for v in out]


def extract_features(
    imu: np.ndarray, emg: np.ndarray, valid_len: np.ndarray, fs: float = 100.0
) -> pd.DataFrame:
    """One row of features per example; see the module docstring for the column table.

    Parameters
    ----------
    imu : (N, 12, T) thigh ``[ax ay az gx gy gz]`` then shank, canonical frame, g and deg/s.
    emg : (N, 2, T) envelopes of ``[quadriceps (rectus femoris), hamstrings]``, per-subject
        normalised.
    valid_len : (N,) samples before edge padding. Only ``[:, :valid_len[i]]`` is read.
    """
    imu = np.asarray(imu, dtype=np.float64)
    emg = np.asarray(emg, dtype=np.float64)
    lens = np.clip(np.asarray(valid_len, dtype=np.int64), 1, imu.shape[-1])
    rows = [_one(imu[i], emg[i], int(lens[i]), fs) for i in range(imu.shape[0])]
    return pd.DataFrame(np.asarray(rows).reshape(-1, len(FEATURE_NAMES)), columns=FEATURE_NAMES)
