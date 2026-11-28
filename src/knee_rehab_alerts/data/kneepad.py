"""KneE-PAD reader (Kasnesis et al., Scientific Data 2025; Zenodo 10.5281/zenodo.12112951).

31 patients with knee pathologies, 8 Delsys Trigno Avanti sensors (4 per leg: rectus
femoris, hamstrings, tibialis anterior, gastrocnemius), each with 1 EMG channel at
1259.26 Hz and a 6-axis IMU at 148.15 Hz. One folder per repetition:
``dataset/Subject_<s>/<label>/Trial_<t>/{emg,imu}.npy``.

Layout, checked against the authors' code and the data themselves:

- ``emg.npy`` is (8, T_emg): row ``k`` is sensor ``k + 1``.
- ``imu.npy`` is (48, T_imu), sensor-major: sensor ``k`` occupies rows ``6k .. 6k+5`` as
  ``[ax, ay, az, gx, gy, gz]`` in g and deg/s.
- Sensor axes: Y runs along the limb toward the foot, Z out of the skin, X medio-lateral,
  with the same global orientation on both legs (squat gyro-x correlation between legs:
  0.97). Hence the mapping to the canonical frame of ``signal.py``:
  ``X = KP_y, Y = -KP_x, Z = KP_z``, then mirroring for the left leg. Verified on the data:
  seated thigh ``az ≈ +0.9 g``; ``d(inclination)/dt`` vs ``-gy`` correlation 0.83-0.91.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from knee_rehab_alerts.signal import mirror_left

EMG_FS = 34000 / 27  # 1259.259... Hz, as reported in metadata.txt
IMU_FS = 4000 / 27  # 148.148... Hz

LABELS: dict[int, str] = {
    0: "squat_correct",
    1: "squat_weight_shift",  # weight transferred onto the healthy leg
    2: "squat_injured_leg_forward",  # injured leg placed in front of the healthy one
    3: "extension_correct",
    4: "extension_partial_rom",  # no full range of motion
    5: "extension_thigh_lift",  # thigh lifted off the chair
    6: "gait_correct",
    7: "gait_no_full_extension",  # injured knee never fully extended
    8: "gait_hip_abduction",  # straight leg swung out with hip abduction
}
EXERCISES: tuple[str, ...] = ("squat", "extension", "gait")
CORRECT_LABELS: frozenset[int] = frozenset({0, 3, 6})

# Sensor index (0-based) of each muscle on each leg.
MUSCLES: tuple[str, ...] = ("rectus_femoris", "hamstrings", "tibialis_anterior", "gastrocnemius")
SENSOR_INDEX: dict[tuple[str, str], int] = {
    (leg, muscle): (0 if leg == "right" else 4) + i
    for leg in ("right", "left")
    for i, muscle in enumerate(MUSCLES)
}

# KneE-PAD axes -> canonical axes, applied to the acc triplet and the gyro triplet alike.
_AXIS_PERMUTATION = np.array([1, 0, 2])  # canonical X, Y, Z <- KP y, x, z
_AXIS_SIGN = np.array([1.0, -1.0, 1.0])


def exercise_of(label: int) -> str:
    return EXERCISES[label // 3]


@dataclass(frozen=True)
class Subject:
    id: int
    sex: str
    height_m: float
    weight_kg: float
    age: int
    injured_leg: str  # "left" | "right"
    pathology: str


@dataclass(frozen=True)
class Trial:
    subject: int
    label: int
    trial: int
    emg: np.ndarray  # (8, T_emg) mV
    imu: np.ndarray  # (48, T_imu) raw KneE-PAD axes

    @property
    def uid(self) -> str:
        return f"S{self.subject:02d}-L{self.label}-T{self.trial:02d}"


def load_subjects(root: Path) -> dict[int, Subject]:
    """Parse Table 1 of ``metadata.txt`` (heights are given in metres despite the header)."""
    subjects: dict[int, Subject] = {}
    for line in (Path(root) / "metadata.txt").read_text().splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) == 7 and parts[0].isdigit():
            sid = int(parts[0])
            subjects[sid] = Subject(
                id=sid,
                sex=parts[1].lower(),
                height_m=float(parts[2]),
                weight_kg=float(parts[3]),
                age=int(parts[4]),
                injured_leg=parts[5].lower(),
                pathology=parts[6].lower(),
            )
    if len(subjects) != 31:
        raise ValueError(f"expected 31 subjects in metadata.txt, found {len(subjects)}")
    return subjects


_TRIAL_RE = re.compile(r"Subject_(\d+)/(\d)/Trial_(\d+)$")


def iter_trials(root: Path) -> Iterator[Trial]:
    """Yield every non-empty trial. Two trials ship with an empty IMU file and are skipped."""
    base = Path(root) / "dataset"
    for path in sorted(base.glob("Subject_*/*/Trial_*")):
        m = _TRIAL_RE.search(path.as_posix())
        if m is None:
            continue
        # allow_pickle=False: never execute code from a downloaded file.
        imu = np.load(path / "imu.npy", allow_pickle=False)
        emg = np.load(path / "emg.npy", allow_pickle=False)
        if imu.size == 0 or emg.size == 0:
            continue
        yield Trial(
            subject=int(m[1]),
            label=int(m[2]),
            trial=int(m[3]),
            emg=emg.astype(np.float32),
            imu=imu.astype(np.float32),
        )


def segment_imu(trial: Trial, leg: str, muscle: str) -> np.ndarray:
    """IMU of one sensor (6, T) in the canonical frame (mirrored if on the left leg)."""
    k = SENSOR_INDEX[(leg, muscle)]
    raw = trial.imu[6 * k : 6 * k + 6]
    acc = raw[0:3][_AXIS_PERMUTATION] * _AXIS_SIGN[:, None]
    gyr = raw[3:6][_AXIS_PERMUTATION] * _AXIS_SIGN[:, None]
    seg = np.concatenate([acc, gyr]).astype(np.float32)
    return mirror_left(seg) if leg == "left" else seg


def sensor_emg(trial: Trial, leg: str, muscle: str) -> np.ndarray:
    """EMG of one sensor (T_emg,) in mV."""
    return trial.emg[SENSOR_INDEX[(leg, muscle)]]
