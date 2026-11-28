"""Export the trained CNN to ONNX so it runs without PyTorch (e.g. in the demo app).

The exported graph takes **raw physical inputs** (IMU in g and deg/s, EMG envelope already
normalised per subject, valid length in samples) and does the channel standardisation
inside, so the app never has to know the training statistics.

Usage: ``uv run python -m knee_rehab_alerts.export``
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from knee_rehab_alerts.data.build import LENGTH, Built
from knee_rehab_alerts.models.cnn import CNNClassifier

OPSET = 17


class _Deployed(nn.Module):
    """Standardisation + network, with raw inputs and logits as output."""

    def __init__(self, clf: CNNClassifier):
        super().__init__()
        self.net = clf.net_.eval()
        self.has_emg = self.net.emg_stem is not None
        self.register_buffer("imu_mean", clf.imu_mean_.detach().cpu().reshape(1, -1, 1))
        self.register_buffer("imu_std", clf.imu_std_.detach().cpu().reshape(1, -1, 1))
        if self.has_emg:
            self.register_buffer("emg_mean", clf.emg_mean_.detach().cpu().reshape(1, -1, 1))
            self.register_buffer("emg_std", clf.emg_std_.detach().cpu().reshape(1, -1, 1))

    def forward(self, imu, *rest):
        emg, valid_len = (rest[0], rest[1]) if self.has_emg else (None, rest[0])
        imu = (imu - self.imu_mean) / self.imu_std
        if emg is not None:
            emg = (emg - self.emg_mean) / self.emg_std
        return self.net(imu, emg, valid_len)


def export_onnx(model_dir: Path, out: Path) -> Path:
    """Export ``model_dir/model.pt`` to ``out`` (opset 17, dynamic batch axis)."""
    clf = CNNClassifier.load(Path(model_dir) / "model.pt")
    wrapper = _Deployed(clf).eval()
    c_imu = wrapper.imu_mean.shape[1]
    args = [torch.zeros(2, c_imu, LENGTH)]
    names = ["imu"]
    if wrapper.has_emg:
        args.append(torch.zeros(2, wrapper.emg_mean.shape[1], LENGTH))
        names.append("emg")
    args.append(torch.full((2,), LENGTH, dtype=torch.int64))
    names.append("valid_len")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        tuple(args),
        str(out),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={n: {0: "batch"} for n in [*names, "logits"]},
        opset_version=OPSET,
        dynamo=False,
    )
    return out


def _torch_logits(model_dir: Path, built: Built, idx: np.ndarray) -> np.ndarray:
    clf = CNNClassifier.load(Path(model_dir) / "model.pt")
    wrapper = _Deployed(clf).eval()
    inputs = [torch.from_numpy(built.imu[idx])]
    if wrapper.has_emg:
        inputs.append(torch.from_numpy(built.emg[idx]))
    inputs.append(torch.from_numpy(built.valid_len[idx]))
    with torch.no_grad():
        return wrapper(*inputs).numpy()


def verify(model_dir: Path, onnx_path: Path, n: int = 64, data: Path | None = None) -> dict:
    """Compare torch and onnxruntime on ``n`` real examples; report size and latency."""
    import onnxruntime as ort

    data = data or Path("data/processed/kneepad_brace.npz")
    built = Built.load(data)
    idx = np.random.default_rng(0).choice(len(built.label), size=n, replace=False)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]

    def feed(sel: np.ndarray) -> dict:
        arrays = {"imu": built.imu[sel], "emg": built.emg[sel], "valid_len": built.valid_len[sel]}
        return {k: arrays[k] for k in names}

    diff = float(np.abs(_torch_logits(model_dir, built, idx) - sess.run(None, feed(idx))[0]).max())
    assert diff < 1e-3, f"torch and ONNX logits differ by {diff:.2e}"

    one = feed(idx[:1])
    for _ in range(10):
        sess.run(None, one)
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, one)
        times.append(time.perf_counter() - t0)
    return {
        "inputs": names,
        "max_abs_logit_diff": diff,
        "size_kb": Path(onnx_path).stat().st_size / 1024,
        "latency_ms_median": float(np.median(times) * 1e3),
    }


def main() -> None:
    out_dir = Path("app/models")
    for name in ("cnn_brace", "cnn_brace_noemg"):
        model_dir = Path("runs/final") / name
        onnx_path = export_onnx(model_dir, out_dir / f"{name}.onnx")
        shutil.copy(model_dir / "calibration.json", out_dir / f"{name}.calibration.json")
        r = verify(model_dir, onnx_path)
        print(
            f"{name}: inputs {r['inputs']} | {r['size_kb']:.0f} KB | "
            f"max |logit diff| {r['max_abs_logit_diff']:.2e} | "
            f"CPU latency {r['latency_ms_median']:.2f} ms/example (median of 200)"
        )


if __name__ == "__main__":
    main()
