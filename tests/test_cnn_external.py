import numpy as np
import torch

from knee_rehab_alerts.external import segment_repetitions
from knee_rehab_alerts.models import Inputs
from knee_rehab_alerts.models.cnn import CNNClassifier, TwoStreamCNN, _rotations, augment


def _toy(n=48, length=600, c_emg=2, seed=0):
    rng = np.random.default_rng(seed)
    imu = rng.normal(size=(n, 12, length)).astype(np.float32)
    emg = None if c_emg == 0 else rng.random((n, c_emg, length)).astype(np.float32)
    y = np.tile(np.arange(9), n // 9 + 1)[:n]
    imu[:, 4] += y[:, None] * 0.5  # a learnable signal
    return Inputs(imu, emg, rng.integers(300, length + 1, n)), y


def test_forward_shapes_with_and_without_emg():
    for c_emg in (2, 0):
        net = TwoStreamCNN(12, c_emg)
        imu = torch.randn(4, 12, 600)
        emg = torch.randn(4, 2, 600) if c_emg else None
        out = net(imu, emg, torch.tensor([600, 450, 300, 1]))
        assert out.shape == (4, 9) and torch.isfinite(out).all()


def test_masked_pooling_ignores_samples_beyond_the_receptive_field():
    """Pooling skips padded positions; padding still reaches valid positions through the
    convolutions' receptive field (~±350 samples), which is why padding must be realistic
    (edge padding) and identical in training and deployment."""
    net = TwoStreamCNN(12, 2).eval()
    imu, emg = torch.randn(1, 12, 600), torch.randn(1, 2, 600)
    vl = torch.tensor([50])
    a = net(imu, emg, vl)
    imu2, emg2 = imu.clone(), emg.clone()
    imu2[..., 450:] = 99.0  # beyond valid_len + receptive field
    emg2[..., 450:] = 99.0
    torch.testing.assert_close(a, net(imu2, emg2, vl))


def test_rotations_are_rotations():
    r = _rotations(16, 10.0, torch.Generator().manual_seed(0), "cpu")
    eye = torch.eye(3).expand(16, 3, 3)
    torch.testing.assert_close(r @ r.transpose(1, 2), eye, atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(16), atol=1e-5, rtol=0)


def test_augment_keeps_shapes_and_valid_lengths_in_range():
    x, _ = _toy(8)
    imu, emg, vl = augment(
        torch.from_numpy(x.imu),
        torch.from_numpy(x.emg),
        torch.from_numpy(x.valid_len),
        torch.Generator().manual_seed(1),
    )
    assert imu.shape == (8, 12, 600) and emg.shape == (8, 2, 600)
    assert (vl >= 1).all() and (vl <= 600).all()


def test_fit_predict_save_load_roundtrip(tmp_path):
    x, y = _toy()
    model = CNNClassifier(epochs=2, batch_size=16, device="cpu").fit(x, y, x, y)
    p = model.predict_proba(x)
    np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-5)
    model.save(tmp_path / "m.pt")
    again = CNNClassifier.load(tmp_path / "m.pt")
    np.testing.assert_allclose(again.predict_proba(x), p, rtol=1e-4, atol=1e-5)


def test_segment_repetitions_finds_each_squat():
    fs = 100.0
    t = np.arange(0, 30, 1 / fs)
    angle = 45 * (1 - np.cos(2 * np.pi * t / 2.5))  # 12 squats of 2.5 s, 0 -> 90 deg
    reps = segment_repetitions(angle, fs, "flexion_peak")
    assert len(reps) == 12
    durations = np.diff(np.array(reps), axis=1).ravel() / fs
    assert np.allclose(durations[1:-1], 2.5, atol=0.05)


def test_segment_repetitions_extension_troughs():
    fs = 100.0
    t = np.arange(0, 20, 1 / fs)
    angle = 50 + 40 * np.cos(2 * np.pi * t / 2.0)  # seated: 90 -> 10 -> 90, every 2 s
    assert len(segment_repetitions(angle, fs, "extension_trough")) == 10
