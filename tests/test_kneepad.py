"""KneE-PAD reader and builder, on a tiny fake dataset written to tmp_path (no download)."""

from pathlib import Path

import numpy as np
import pytest

from knee_rehab_alerts.data import build as B
from knee_rehab_alerts.data import kneepad as kp

METADATA_HEADER = (
    "Table 1. Anthropometric data\n"
    "Participant ID\tGender (M/F)\tHeight (CM)\tWeight(KG)\tAge (Years)\tLeg\tPathology\n"
)


def _fake_dataset(root: Path, n_subjects: int = 31) -> None:
    lines = [METADATA_HEADER]
    for s in range(1, n_subjects + 1):
        leg = "left" if s % 2 else "right"
        lines.append(f"{s}\tMale\t1.80\t80\t40\t{leg}\tmeniscus\n")
    (root / "metadata.txt").write_text("".join(lines))
    rng = np.random.default_rng(0)
    for s in (1, 2):
        for label, seconds in ((0, 3.0), (6, 12.0)):
            d = root / "dataset" / f"Subject_{s}" / str(label) / "Trial_1"
            d.mkdir(parents=True)
            t_imu, t_emg = round(seconds * kp.IMU_FS), round(seconds * kp.EMG_FS)
            imu = rng.normal(scale=0.01, size=(48, t_imu))
            for k in range(8):  # standing: KneE-PAD y axis along the limb reads -1 g
                imu[6 * k + 1] -= 1.0
            np.save(d / "imu.npy", imu)
            np.save(d / "emg.npy", rng.normal(scale=0.05, size=(8, t_emg)))
    empty = root / "dataset" / "Subject_3" / "6" / "Trial_1"
    empty.mkdir(parents=True)
    np.save(empty / "imu.npy", np.zeros((0,)))
    np.save(empty / "emg.npy", np.zeros((0,)))


@pytest.fixture
def root(tmp_path):
    _fake_dataset(tmp_path)
    return tmp_path


def test_subjects_and_empty_trials(root):
    subjects = kp.load_subjects(root)
    assert subjects[1].injured_leg == "left" and subjects[2].injured_leg == "right"
    trials = list(kp.iter_trials(root))
    assert len(trials) == 4  # the empty trial is skipped
    assert {t.uid for t in trials} >= {"S01-L0-T01", "S02-L6-T01"}


def test_canonical_frame_standing(root):
    trial = next(kp.iter_trials(root))
    for leg in ("left", "right"):
        seg = kp.segment_imu(trial, leg, "tibialis_anterior")
        assert abs(seg[0].mean() + 1.0) < 0.05  # standing: ax ≈ -1 g on both legs


def test_build_shapes_windows_and_views(root):
    for view, (c_imu, c_emg) in {"brace": (12, 2), "full": (48, 8)}.items():
        built = B.build(root, view)
        assert built.imu.shape[1:] == (c_imu, B.LENGTH)
        assert built.emg.shape[1:] == (c_emg, B.LENGTH)
        assert len(built.imu_channels) == c_imu and len(built.emg_channels) == c_emg
    # a 3 s squat gives 1 padded example; a 12 s walk gives (1200 - 600) / 100 + 1 = 7 windows
    built = B.build(root, "brace")
    per_label = np.bincount(built.label, minlength=9)
    assert per_label[0] == 2 and per_label[6] == 2 * 7
    assert built.valid_len[built.label == 0].max() == 300
    # EMG scaled per subject: each subject's 95th percentile becomes 1
    for s in (1, 2):
        np.testing.assert_allclose(np.percentile(built.emg[built.subject == s][:, 0], 95), 1.0)


def test_save_load_roundtrip(root, tmp_path):
    built = B.build(root, "brace")
    path = tmp_path / "out" / "x.npz"
    built.save(path)
    again = B.Built.load(path)
    np.testing.assert_array_equal(again.imu, built.imu)
    assert again.emg_scale == built.emg_scale


def test_fit_length_pads_with_last_value():
    x = np.arange(10, dtype=float)[None, :]
    y, valid = B.fit_length(x, 15)
    assert valid == 10 and y.shape == (1, 15) and (y[0, 10:] == 9).all()
    y, valid = B.fit_length(np.arange(20, dtype=float)[None, :], 10)
    assert valid == 10 and y[0, 0] == 5  # centre crop
