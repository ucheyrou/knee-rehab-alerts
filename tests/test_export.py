import numpy as np
import onnxruntime as ort
import torch

from knee_rehab_alerts.export import export_onnx
from knee_rehab_alerts.models.cnn import CNNClassifier, TwoStreamCNN


def _tiny(c_emg: int) -> CNNClassifier:
    torch.manual_seed(0)
    clf = CNNClassifier(device="cpu", width=8, n_blocks=2)
    clf.net_ = TwoStreamCNN(12, c_emg, width=8, n_blocks=2).eval()
    # Non-trivial BatchNorm statistics and a fake scaler, so the in-graph scaling matters.
    for m in clf.net_.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, 0.3)
            m.running_var.uniform_(0.5, 2.0)
    clf.imu_mean_ = torch.linspace(-1, 1, 12)
    clf.imu_std_ = torch.linspace(0.5, 2, 12)
    if c_emg:
        clf.emg_mean_ = torch.tensor([0.3, 0.5])
        clf.emg_std_ = torch.tensor([0.4, 0.8])
    return clf


def _check(tmp_path, c_emg: int) -> None:
    clf = _tiny(c_emg)
    clf.save(tmp_path / "model.pt")
    onnx_path = export_onnx(tmp_path, tmp_path / "m.onnx")

    rng = np.random.default_rng(1)
    imu = rng.normal(size=(3, 12, 600)).astype(np.float32)
    emg = rng.random((3, 2, 600)).astype(np.float32)
    valid = np.array([600, 431, 77], dtype=np.int64)

    feed = {"imu": imu, "valid_len": valid}
    if c_emg:
        feed["emg"] = emg
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert {i.name for i in sess.get_inputs()} == set(feed)
    got = sess.run(None, feed)[0]

    scaled = (torch.from_numpy(imu) - clf.imu_mean_[None, :, None]) / clf.imu_std_[None, :, None]
    e = None
    if c_emg:
        e = (torch.from_numpy(emg) - clf.emg_mean_[None, :, None]) / clf.emg_std_[None, :, None]
    with torch.no_grad():
        want = clf.net_(scaled, e, torch.from_numpy(valid)).numpy()
    assert got.shape == (3, 9)
    assert np.abs(got - want).max() < 1e-4

    # the batch axis is dynamic
    one = {k: v[:1] for k, v in feed.items()}
    assert sess.run(None, one)[0].shape == (1, 9)


def test_onnx_matches_torch_with_emg(tmp_path):
    _check(tmp_path, 2)


def test_onnx_matches_torch_imu_only(tmp_path):
    _check(tmp_path, 0)
