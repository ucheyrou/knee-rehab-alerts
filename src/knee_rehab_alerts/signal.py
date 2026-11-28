"""Signal processing shared by every dataset: frame conventions, resampling, EMG envelope.

Canonical sensor frame
----------------------
Every IMU signal in this project is expressed in the same per-segment frame, whatever
dataset it comes from, so that a model trained on one source can read another:

- **X** along the segment, pointing distally (toward the foot). Standing still, the
  accelerometer reads the upward specific force, so ``ax ≈ -1 g``.
- **Z** out of the skin. Seated with the thigh horizontal, the thigh reads ``az ≈ +1 g``.
- **Y** medial, the knee flexion axis. ``Y = Z × X`` is right-handed for a right leg; left-leg
  data are mirrored (:func:`mirror_left`) so that Y is medial for both legs and the model
  never has to learn two versions of the same movement.

Channel order per segment is ``[ax, ay, az, gx, gy, gz]``, acceleration in g, angular rate
in deg/s.

With this convention, the sagittal inclination of a segment is ``atan2(az, -ax)`` (0° when
vertical), its rate of change is ``-gy``, and the knee flexion angle is
``inclination(thigh) - inclination(shank)`` (0° straight, positive in flexion).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as ss

# Indices inside a 6-channel segment block.
AX, AY, AZ, GX, GY, GZ = range(6)


def mirror_left(segment: np.ndarray) -> np.ndarray:
    """Mirror a left-leg segment (6, T) across the sagittal plane.

    A reflection flips the medio-lateral coordinate of a vector (acceleration ``ay``) but,
    because angular velocity is a pseudo-vector, it keeps the component normal to the
    mirror (``gy``) and flips the two others (``gx``, ``gz``).
    """
    out = segment.copy()
    out[[AY, GX, GZ]] *= -1.0
    return out


def resample(x: np.ndarray, fs_in: float, fs_out: float, axis: int = -1) -> np.ndarray:
    """Polyphase resampling along ``axis``, with the anti-aliasing filter it implies.

    The ratio is turned into a small fraction (148.148 Hz -> 100 Hz is 27/40), which makes
    ``resample_poly`` exact and fast.
    """
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    if ratio == 1:
        return x.copy()
    return ss.resample_poly(x, ratio.numerator, ratio.denominator, axis=axis)


def emg_envelope(
    emg: np.ndarray,
    fs: float = 1000.0,
    fs_out: float = 100.0,
    highpass_hz: float = 20.0,
    window_s: float = 0.100,
) -> np.ndarray:
    """Causal EMG envelope: 20 Hz high-pass, moving RMS over 100 ms, downsampled.

    Every step is **causal** (it only uses past samples), because that is what a phone can
    compute while the patient moves. Training on zero-phase (``filtfilt``) envelopes and
    deploying causal ones would show the model a signal it never saw: a classic, silent
    train/serve mismatch.

    ``emg`` is (channels, T) at ``fs``; the result is (channels, T * fs_out / fs).
    """
    sos = ss.butter(4, highpass_hz, btype="highpass", fs=fs, output="sos")
    hp = ss.sosfilt(sos, emg, axis=-1)
    n = max(1, round(window_s * fs))
    power = ss.lfilter(np.ones(n) / n, [1.0], hp**2, axis=-1)
    env = np.sqrt(np.maximum(power, 0.0))
    step = round(fs / fs_out)
    return env[..., step - 1 :: step]


def inclination_from_acc(segment: np.ndarray) -> np.ndarray:
    """Sagittal inclination (deg) from gravity alone: exact when still, noisy when moving."""
    return np.degrees(np.arctan2(segment[AZ], -segment[AX]))


def inclination(segment: np.ndarray, fs: float = 100.0, tau_s: float = 0.5) -> np.ndarray:
    """Complementary filter: trust the gyroscope at short time scales, gravity at long ones.

    Integrating ``-gy`` gives a smooth angle that drifts; the accelerometer gives a
    drift-free angle that is noisy during movement. A first-order blend with time constant
    ``tau_s`` keeps the best of both.
    """
    dt = 1.0 / fs
    alpha = tau_s / (tau_s + dt)
    acc_angle = inclination_from_acc(segment)
    rate = -segment[GY]
    # angle[t] = alpha * (angle[t-1] + rate[t] * dt) + (1 - alpha) * acc_angle[t],
    # written as a first-order IIR filter so that it runs in C instead of a Python loop.
    drive = alpha * rate * dt + (1.0 - alpha) * acc_angle
    out = np.empty_like(acc_angle)
    out[0] = acc_angle[0]
    if acc_angle.shape[0] > 1:
        out[1:], _ = ss.lfilter([1.0], [1.0, -alpha], drive[1:], zi=[alpha * acc_angle[0]])
    return out


def knee_angle(thigh: np.ndarray, shank: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """Knee flexion angle (deg): 0° straight leg, positive in flexion."""
    return inclination(thigh, fs) - inclination(shank, fs)
