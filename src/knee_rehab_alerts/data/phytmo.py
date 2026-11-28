"""PHYTMO dataset loader (Garcia-de-Villa et al., Sci. Data 2022, Zenodo 6319979, CC BY 4.0).

Used only for EXTERNAL validation: lower-limb IMUs (thigh + shin) for squat (SQT) and knee
flexion-extension (KFE), correct (flag 0) and wrong (flag 1) series.

Raw format (verified on the files)
----------------------------------
``inertial/lower/<group>/<L|R><shin|thigh>/<G><NN><EEE><L|R if KFE><0|1>_<series>.csv``, one CSV
per sensor, header ``Time (s), Gyroscope X/Y/Z (deg/s), Accelerometer X/Y/Z (g), Magnetometer
X/Y/Z (uT)``. Acc/gyro are ~100 Hz (magnetometer values are repeated, ~20 Hz) and already in g
and deg/s. Flag 0 = correct, 1 = wrong (paper, Data Records). SQT is a chair sit-to-stand squat
recorded on both legs at once (no leg letter); KFE is one leg (letter in the name).
The per-sensor ``Time`` columns do not share an origin (offsets of seconds), so time stamps
cannot be used to align sensors. The authors synchronised the IMUs at the start of each recording
and trimmed erroneous data: of 676 thigh/shin file pairs, 636 have identical row counts and 40
differ (median 3 rows, up to ~1000 rows, i.e. a truncated tail), so we align by sample index from
the start and crop to the shortest. Residual thigh/shank lag could not be measured precisely
(median ~1 sample = 10 ms by cross-correlating squat gyro-Y). Sampling is ~100 Hz on average.
No repetition boundaries / annotations exist in the files: a recording is a whole series
(>= 8 repetitions) and repetitions must be segmented downstream.

Axis mapping (found empirically, see ``verify_frame``)
------------------------------------------------------
Raw IMU frame (right-handed): X points to the ceiling when standing (acc X = +1 g), Z is out of the
anterior skin surface, Y = Z x X is the mediolateral axis (the paper's Y/Z description does not
match: the sagittal-plane rotation is about raw Y). Canonical frame, per segment:

    ax = -X_acc, ay = -Y_acc, az = +Z_acc, gx = -X_gyr, gy = -Y_gyr, gz = +Z_gyr

(a 180 degree rotation about Z, det = +1) giving x distal, z anterior, y = z x x. Left-leg sensors
carry the same raw orientation, so they get the extra mirror ay, gx, gz -> -ay, -gx, -gz
(gy unchanged), i.e. in total ay = +Y_acc, gx = +X_gyr, gz = -Z_gyr for left sensors.

Verification over the 442 recordings (30 subjects), medians: standing ax thigh -0.99 / shank -1.01;
corr(d incl/dt, -gy) thigh 0.91 / shank 0.79 (2 Hz low-pass; always positive for squats);
corr(d knee/dt, gy_shank - gy_thigh) 0.86; squat knee flexion peak ~105 deg. (KFE: the seated
thigh never gets vertical, so only the shank ax check applies there.)
"""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from remotezip import RemoteIOError, RemoteZip
from scipy.signal import butter, filtfilt

ZENODO_URL = "https://zenodo.org/api/records/6319979/files/PHYTMO.zip/content"
_HEADERS = {"User-Agent": "research-client"}
_MEMBER_RE = re.compile(
    r"^inertial/lower/(?P<group>[A-E])/(?P<sensor>[LR](?:shin|thigh))/"
    r"(?P<subject>[A-E]\d{2})(?P<exercise>[A-Z]{3})(?P<leg>[LR]?)(?P<flag>[01])_(?P<series>\d+)\.csv$"
)
DEFAULT_DEST = Path("data/raw/phytmo")


def _open_zip(retries: int = 8) -> RemoteZip:
    """Open the remote archive, backing off when Zenodo answers 429 (rate limit)."""
    for attempt in range(retries):
        try:
            return RemoteZip(ZENODO_URL, headers=_HEADERS)
        except (RemoteIOError, requests.RequestException):
            time.sleep(5.0 * 2**attempt)
    raise RuntimeError("could not open the remote PHYTMO archive")


def download_subset(
    dest: Path = DEFAULT_DEST, exercises: tuple[str, ...] = ("SQT", "KFE")
) -> list[Path]:
    """Extract only the lower-limb IMU CSVs of ``exercises`` from the remote 3.7 GB zip.

    Zenodo serves HTTP range requests, so ``remotezip`` reads the central directory and then only
    the byte ranges of the wanted members (~140 MB instead of 3.7 GB). Zenodo rate-limits bursts
    (HTTP 429), so we go sequentially and back off on errors. A file is skipped only when its size
    matches the archive listing, so an interrupted run never leaves a truncated CSV behind.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    zf = _open_zip()
    try:
        infos = zf.infolist()
        (dest / "_archive_listing.txt").write_text("\n".join(i.filename for i in infos) + "\n")
        wanted = []
        for info in infos:
            m = _MEMBER_RE.match(info.filename)
            if m and m["exercise"] in exercises:
                wanted.append(info)
        for info in wanted:
            target = dest / info.filename
            out.append(target)
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            for attempt in range(8):
                try:
                    tmp = dest / "_tmp"
                    path = Path(zf.extract(info, tmp))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
                    break
                except (RemoteIOError, requests.RequestException):
                    time.sleep(2.0 * 2**attempt)
                    zf.close()
                    zf = _open_zip()
                    infos_by_name = {i.filename: i for i in zf.infolist()}
                    info = infos_by_name[info.filename]
            else:
                raise RuntimeError(f"could not download {info.filename}")
    finally:
        zf.close()
        shutil.rmtree(dest / "_tmp", ignore_errors=True)
    return out


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

EXERCISE_NAMES = {"SQT": "squat", "KFE": "knee_flex_ext"}
_LEG_NAMES = {"R": "right", "L": "left"}
_FILE_RE = re.compile(
    r"^(?P<subject>[A-E]\d{2})(?P<exercise>[A-Z]{3})(?P<leg>[LR]?)(?P<flag>[01])_(?P<series>\d+)\.csv$"
)
# Raw column order used below: acc X/Y/Z (g) then gyro X/Y/Z (deg/s).
_ACC_COLS = ["Accelerometer X (g)", "Accelerometer Y (g)", "Accelerometer Z (g)"]
_GYR_COLS = ["Gyroscope X (deg/s)", "Gyroscope Y (deg/s)", "Gyroscope Z (deg/s)"]
# Raw -> canonical sign per channel [ax, ay, az, gx, gy, gz]: 180 deg rotation about Z, so that
# X points distally instead of to the ceiling (see module docstring).
_RAW_TO_CANON = np.array([-1, -1, 1, -1, -1, 1], dtype=np.float32)
# Extra mirror for left-leg sensors so that Y points medially for both legs.
_LEFT_MIRROR = np.array([1, -1, 1, -1, 1, -1], dtype=np.float32)


@dataclass(frozen=True)
class PhytmoRecording:
    """One whole series (>= 8 repetitions) of one leg, thigh and shank IMUs, canonical frame."""

    subject: str  # e.g. "A01"
    age_group: str  # "A".."E"
    exercise: str  # "squat" | "knee_flex_ext"
    leg: str  # "right" | "left"
    correct: bool
    series: int
    imu: np.ndarray  # float32 (12, T): thigh [ax..gz] then shank [ax..gz]; g and deg/s
    fs: float = 100.0


def _read_raw(path: Path) -> np.ndarray:
    """Read one sensor CSV as a (6, T) float array [acc xyz (g), gyro xyz (deg/s)], raw frame."""
    df = pd.read_csv(path, usecols=_ACC_COLS + _GYR_COLS)
    return df[_ACC_COLS + _GYR_COLS].to_numpy(dtype=np.float32).T


def to_canonical(raw: np.ndarray, left: bool) -> np.ndarray:
    """Map a raw (6, T) segment signal to the canonical frame (mirroring left-leg sensors)."""
    sign = _RAW_TO_CANON * (_LEFT_MIRROR if left else 1.0)
    return (raw * sign[:, None]).astype(np.float32)


def _sensor_path(root: Path, group: str, sensor: str, stem: str) -> Path:
    return root / "inertial" / "lower" / group / sensor / stem


def load_recordings(
    root: Path = DEFAULT_DEST, exercises: tuple[str, ...] = ("SQT", "KFE")
) -> list[PhytmoRecording]:
    """Load every complete thigh+shank recording found under ``root`` (output of download_subset).

    Squats are recorded on both legs at once, so each squat series yields one recording per leg;
    KFE series name their exercised leg. Series missing a sensor file, or containing NaNs, are skipped.
    """
    root = Path(root)
    recs: list[PhytmoRecording] = []
    base = root / "inertial" / "lower"
    for thigh_path in sorted(base.glob("[A-E]/[LR]thigh/*.csv")):
        m = _FILE_RE.match(thigh_path.name)
        if m is None or m["exercise"] not in exercises:
            continue
        side = thigh_path.parent.name[0]  # sensor side: "L" or "R"
        if m["exercise"] == "KFE" and m["leg"] != side:
            continue  # the other leg's sensors are at rest during one-leg KFE
        group = thigh_path.parent.parent.name
        shin_path = _sensor_path(root, group, f"{side}shin", thigh_path.name)
        if not shin_path.exists():
            continue
        thigh, shin = _read_raw(thigh_path), _read_raw(shin_path)
        # Files are already cut to the synchronised window; align by index, crop to be safe.
        n = min(thigh.shape[1], shin.shape[1])
        left = side == "L"
        imu = np.concatenate([to_canonical(thigh[:, :n], left), to_canonical(shin[:, :n], left)])
        if not np.isfinite(imu).all():
            continue  # corrupted export (e.g. C02 left shank: ~40 % NaN rows); unusable
        recs.append(
            PhytmoRecording(
                subject=m["subject"],
                age_group=group,
                exercise=EXERCISE_NAMES[m["exercise"]],
                leg=_LEG_NAMES[side],
                correct=m["flag"] == "0",
                series=int(m["series"]),
                imu=np.ascontiguousarray(imu, dtype=np.float32),
            )
        )
    return recs


# --------------------------------------------------------------------------------------------
# Frame verification
# --------------------------------------------------------------------------------------------


def _lowpass(x: np.ndarray, fs: float, fc: float = 2.0) -> np.ndarray:
    """Zero-phase 2nd-order low-pass. Squats/KFE move below ~1 Hz; 2 Hz keeps them while removing
    the linear-acceleration contamination of accelerometer-based inclination (6 Hz is too noisy)."""
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x, axis=-1)


def _segment_checks(seg: np.ndarray, fs: float) -> tuple[float, float, np.ndarray]:
    """Return (most-vertical ax, corr(d incl/dt, -gy), inclination in deg) for a (6, T) segment."""
    acc, gyr = _lowpass(seg[:3], fs), _lowpass(seg[3:], fs)
    incl = np.degrees(np.unwrap(np.arctan2(acc[2], -acc[0])))
    d_incl = np.gradient(incl) * fs
    corr = float(np.corrcoef(d_incl, -gyr[1])[0, 1])
    # "Standing" = quiet samples (low turn rate, |acc| ~ 1 g): there ax = -cos(inclination).
    quiet = (np.linalg.norm(gyr, axis=0) < 15.0) & (np.abs(np.linalg.norm(acc, axis=0) - 1) < 0.1)
    ax_std = float(np.percentile(acc[0][quiet], 5)) if quiet.any() else float("nan")
    return ax_std, corr, incl


def verify_frame(rec: PhytmoRecording) -> dict[str, float]:
    """Numeric checks of the canonical frame for one recording (all on 2 Hz low-passed signals).

    - ``ax_vertical_*``: 5th percentile of ax over quiet samples; ~ -1 g when the segment reaches
      the standing posture (X distal, accelerometer reads +1 g upward).
    - ``corr_dincl_gy_*``: corr(d inclination/dt, -gy), expected clearly positive (> 0.6) when the
      sagittal axis is gy with the right sign.
    - ``knee_flex_max/range``: knee angle = incl_thigh - incl_shank (deg), positive in flexion.
    - ``corr_kneerate``: corr(d knee/dt, gy_shank - gy_thigh), same sign convention check.
    """
    fs = rec.fs
    ax_t, c_t, inc_t = _segment_checks(rec.imu[:6], fs)
    ax_s, c_s, inc_s = _segment_checks(rec.imu[6:], fs)
    knee = inc_t - inc_s
    rate = np.gradient(knee) * fs
    gy_diff = _lowpass(rec.imu[10] - rec.imu[4], fs)
    return {
        "ax_vertical_thigh": ax_t,
        "ax_vertical_shank": ax_s,
        "corr_dincl_gy_thigh": c_t,
        "corr_dincl_gy_shank": c_s,
        "knee_flex_max": float(np.percentile(knee, 99)),
        "knee_flex_range": float(np.percentile(knee, 99) - np.percentile(knee, 1)),
        "corr_kneerate": float(np.corrcoef(rate, gy_diff)[0, 1]),
    }


def assert_canonical_frame(recs: list[PhytmoRecording], min_corr: float = 0.6) -> dict[str, float]:
    """Assert the frame conventions hold on median over ``recs``; return the median checks."""
    checks = [verify_frame(r) for r in recs]
    med = {k: float(np.nanmedian([c[k] for c in checks])) for k in checks[0]}
    assert -1.15 < med["ax_vertical_thigh"] < -0.85, med
    assert -1.15 < med["ax_vertical_shank"] < -0.85, med
    assert med["corr_dincl_gy_thigh"] > min_corr, med
    assert med["corr_dincl_gy_shank"] > min_corr, med
    assert med["corr_kneerate"] > min_corr, med
    assert med["knee_flex_max"] > 30.0, med
    return med


if __name__ == "__main__":
    files = download_subset()
    print(f"{len(files)} IMU files in {DEFAULT_DEST}")
    loaded = load_recordings(DEFAULT_DEST)
    print(f"{len(loaded)} recordings, {len({r.subject for r in loaded})} subjects")
    print(assert_canonical_frame(loaded))
