"""Turn raw KneE-PAD trials into fixed-size model inputs, for several sensor "views".

Views
-----
``brace``            the target brace: injured leg only, thigh IMU (rectus femoris sensor),
                     shank IMU (tibialis anterior sensor), EMG of quadriceps (rectus
                     femoris) and hamstrings. 12 IMU + 2 EMG channels.
``brace_bilateral``  the same sensors on both legs (injured first): 24 + 4 channels.
                     Answers "what does a single-leg brace miss?".
``full``             all 8 sensors, injured leg first: 48 + 8 channels. Upper bound.

Examples
--------
Squat and seated-extension trials are single repetitions (2.5-8 s, 95 % under 5 s): one
trial gives one example, padded or centre-cropped to ``LENGTH`` samples. Gait trials are
whole walks (7-31 s): they are cut into overlapping windows. All windows of a trial share
its subject, so the subject-wise split of ``splits.py`` keeps them on the same side.

Usage: ``uv run python -m knee_rehab_alerts.data.build``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from knee_rehab_alerts.data import kneepad as kp
from knee_rehab_alerts.signal import emg_envelope, resample

FS = 100.0  # model sampling rate (the brace's IMU rate)
EMG_RAW_FS = 1000.0  # the brace's raw EMG rate: we resample to it before the envelope
LENGTH = 600  # 6 s at 100 Hz: covers >99 % of single repetitions
GAIT_STEP = 100  # 1 s hop between gait windows

VIEWS: dict[str, dict[str, tuple[str, ...]]] = {
    "brace": {
        "imu": ("rectus_femoris", "tibialis_anterior"),
        "emg": ("rectus_femoris", "hamstrings"),
        "legs": ("injured",),
    },
    "brace_bilateral": {
        "imu": ("rectus_femoris", "tibialis_anterior"),
        "emg": ("rectus_femoris", "hamstrings"),
        "legs": ("injured", "healthy"),
    },
    "full": {"imu": kp.MUSCLES, "emg": kp.MUSCLES, "legs": ("injured", "healthy")},
}
# Which body segment each sensor sits on (two sensors per segment in the "full" view).
SEGMENT_OF = {
    "rectus_femoris": "thigh",
    "hamstrings": "thigh2",
    "tibialis_anterior": "shank",
    "gastrocnemius": "shank2",
}
AXES = ("ax", "ay", "az", "gx", "gy", "gz")


@dataclass
class Built:
    imu: np.ndarray  # (N, C_imu, LENGTH) float32, canonical frame, g and deg/s
    emg: np.ndarray  # (N, C_emg, LENGTH) float32, envelope / per-subject scale
    label: np.ndarray  # (N,) int64, KneE-PAD label 0-8
    subject: np.ndarray  # (N,) int64
    trial_uid: np.ndarray  # (N,) str
    valid_len: np.ndarray  # (N,) int64, samples before padding
    imu_channels: list[str]
    emg_channels: list[str]
    emg_scale: dict[int, list[float]]  # per subject, per EMG channel

    @property
    def exercise(self) -> np.ndarray:
        return self.label // 3

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            imu=self.imu,
            emg=self.emg,
            label=self.label,
            subject=self.subject,
            trial_uid=self.trial_uid,
            valid_len=self.valid_len,
        )
        meta = {
            "imu_channels": self.imu_channels,
            "emg_channels": self.emg_channels,
            "emg_scale": {str(k): v for k, v in self.emg_scale.items()},
            "fs": FS,
            "length": LENGTH,
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, path: Path) -> Built:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(
            imu=z["imu"],
            emg=z["emg"],
            label=z["label"],
            subject=z["subject"],
            trial_uid=z["trial_uid"],
            valid_len=z["valid_len"],
            imu_channels=meta["imu_channels"],
            emg_channels=meta["emg_channels"],
            emg_scale={int(k): v for k, v in meta["emg_scale"].items()},
        )


def _legs(injured: str, which: tuple[str, ...]) -> list[str]:
    healthy = "left" if injured == "right" else "right"
    return [injured if w == "injured" else healthy for w in which]


def trial_signals(
    trial: kp.Trial, injured_leg: str, view: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """One trial -> (imu (C, T), emg envelope (C, T)) at 100 Hz, plus channel names."""
    spec = VIEWS[view]
    imu_blocks, emg_blocks, imu_names, emg_names = [], [], [], []
    for side, leg in zip(spec["legs"], _legs(injured_leg, spec["legs"]), strict=True):
        for muscle in spec["imu"]:
            seg = kp.segment_imu(trial, leg, muscle)
            imu_blocks.append(resample(seg, kp.IMU_FS, FS))
            imu_names += [f"{side}_{SEGMENT_OF[muscle]}_{a}" for a in AXES]
        for muscle in spec["emg"]:
            raw = resample(kp.sensor_emg(trial, leg, muscle), kp.EMG_FS, EMG_RAW_FS)
            emg_blocks.append(emg_envelope(raw[None, :], fs=EMG_RAW_FS, fs_out=FS))
            emg_names.append(f"{side}_emg_{muscle}")
    imu = np.concatenate(imu_blocks)
    emg = np.concatenate(emg_blocks)
    t = min(imu.shape[1], emg.shape[1])
    return imu[:, :t], emg[:, :t], imu_names, emg_names


def fit_length(x: np.ndarray, length: int = LENGTH) -> tuple[np.ndarray, int]:
    """Centre-crop or edge-pad (C, T) to (C, length). Returns the array and the valid length.

    Edge padding repeats the last sample, i.e. "the patient holds the final position". Zero
    padding would instead fake a sudden loss of gravity on the accelerometers.
    """
    t = x.shape[1]
    if t >= length:
        start = (t - length) // 2
        return x[:, start : start + length], length
    return np.pad(x, ((0, 0), (0, length - t)), mode="edge"), t


def windows(x: np.ndarray, length: int = LENGTH, step: int = GAIT_STEP) -> list[np.ndarray]:
    if x.shape[1] <= length:
        return [x]
    starts = range(0, x.shape[1] - length + 1, step)
    return [x[:, s : s + length] for s in starts]


def build(root: Path, view: str = "brace") -> Built:
    subjects = kp.load_subjects(root)
    imus, emgs, labels, subs, uids, lens = [], [], [], [], [], []
    imu_names: list[str] = []
    emg_names: list[str] = []
    for trial in kp.iter_trials(root):
        injured = subjects[trial.subject].injured_leg
        imu, emg, imu_names, emg_names = trial_signals(trial, injured, view)
        both = np.concatenate([imu, emg])
        pieces = windows(both) if kp.exercise_of(trial.label) == "gait" else [both]
        for piece in pieces:
            fixed, valid = fit_length(piece)
            imus.append(fixed[: imu.shape[0]])
            emgs.append(fixed[imu.shape[0] :])
            labels.append(trial.label)
            subs.append(trial.subject)
            uids.append(trial.uid)
            lens.append(valid)

    built = Built(
        imu=np.stack(imus).astype(np.float32),
        emg=np.stack(emgs).astype(np.float32),
        label=np.asarray(labels, dtype=np.int64),
        subject=np.asarray(subs, dtype=np.int64),
        trial_uid=np.asarray(uids),
        valid_len=np.asarray(lens, dtype=np.int64),
        imu_channels=imu_names,
        emg_channels=emg_names,
        emg_scale={},
    )
    normalise_emg_per_subject(built)
    return built


def normalise_emg_per_subject(built: Built, q: float = 95.0) -> None:
    """Divide each subject's EMG envelopes by their own 95th percentile, per channel.

    Absolute EMG amplitude depends on skin, fat and electrode placement, so it cannot be
    compared across people. The brace solves this with a reference contraction at the start
    of each session; KneE-PAD has none, so we use a **label-free** statistic of the subject's
    recordings. It never looks at the labels, which is what keeps it from leaking the answer
    into the input.
    """
    for s in np.unique(built.subject):
        idx = built.subject == s
        block = built.emg[idx]  # (n, C, L)
        scale = np.percentile(block.transpose(1, 0, 2).reshape(block.shape[1], -1), q, axis=1)
        scale = np.maximum(scale, 1e-6)
        built.emg[idx] = block / scale[None, :, None]
        built.emg_scale[int(s)] = [float(v) for v in scale]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/kneepad"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--views", nargs="+", default=list(VIEWS))
    args = parser.parse_args()
    for view in args.views:
        built = build(args.root, view)
        path = args.out / f"kneepad_{view}.npz"
        built.save(path)
        counts = np.bincount(built.label, minlength=9).tolist()
        print(
            f"{view}: {built.imu.shape[0]} examples, imu {built.imu.shape[1:]}, "
            f"emg {built.emg.shape[1:]}, per label {counts} -> {path}"
        )


if __name__ == "__main__":
    main()
