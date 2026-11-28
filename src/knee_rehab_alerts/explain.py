"""Which sensor, and which moment of the repetition, made the network raise an alert?

**Integrated gradients** (Sundararajan et al., 2017). Start from a neutral input (here the
training mean of every channel, i.e. zeros after standardisation), walk in a straight line
to the real repetition, and add up the gradient of the predicted class's score along the
way. Each input sample gets a share of the score, and the shares sum to the difference
between the score of the repetition and the score of the neutral input (the
"completeness" property, checked in :func:`integrated_gradients`).

What it is for: checking that the model looks where a physiotherapist would (the end of
the extension for "partial range", the frontal-plane gyroscope for "hip abduction"), and not
at an artefact such as padding. What it is not: a proof of causality.

Usage: ``uv run python -m knee_rehab_alerts.explain`` (needs ``runs/final/cnn_brace``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from knee_rehab_alerts.data.build import Built
from knee_rehab_alerts.data.kneepad import LABELS
from knee_rehab_alerts.evaluate import mask_to_exercise
from knee_rehab_alerts.models import Inputs
from knee_rehab_alerts.models.cnn import CNNClassifier
from knee_rehab_alerts.signal import knee_angle

GROUPS = {
    "thigh acc": slice(0, 3),
    "thigh gyro": slice(3, 6),
    "shank acc": slice(6, 9),
    "shank gyro": slice(9, 12),
}


def integrated_gradients(
    model: CNNClassifier, x: Inputs, target: int, steps: int = 64
) -> tuple[np.ndarray, np.ndarray | None]:
    """Attributions with the same shapes as ``x.imu`` and ``x.emg`` (one example)."""
    net = model.net_.eval()
    dev = next(net.parameters()).device
    imu = torch.from_numpy(x.imu).to(dev)
    emg = None if x.emg is None else torch.from_numpy(x.emg).to(dev)
    imu, emg = model._scale(imu, emg)
    vl = torch.from_numpy(x.valid_len).to(dev)

    alphas = torch.linspace(0, 1, steps, device=dev)[:, None, None]
    path_imu = (alphas * imu).requires_grad_(True)  # baseline = 0 (training mean)
    path_emg = None if emg is None else (alphas * emg).requires_grad_(True)
    vls = vl.expand(steps)
    logits = net(path_imu, path_emg, vls)[:, target]
    logits.sum().backward()

    attr_imu = (imu * path_imu.grad.mean(0, keepdim=True))[0]
    attr_emg = None if emg is None else (emg * path_emg.grad.mean(0, keepdim=True))[0]
    # Completeness: attributions add up to score(x) - score(baseline), up to the
    # discretisation of the path integral.
    total = attr_imu.sum() + (0 if attr_emg is None else attr_emg.sum())
    gap = (logits[-1] - logits[0]).item()
    assert abs(total.item() - gap) < 0.1 * max(1.0, abs(gap)), (total.item(), gap)
    return attr_imu.detach().cpu().numpy(), (
        None if attr_emg is None else attr_emg.detach().cpu().numpy()
    )


def figure(model: CNNClassifier, built: Built, picks: list[int]) -> plt.Figure:
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.6 * len(picks)), sharex=True)
    for ax, i in zip(np.atleast_1d(axes), picks, strict=True):
        x = Inputs.from_built(built, np.array([i]))
        proba = mask_to_exercise(model.predict_proba(x), built.label[[i]] // 3)[0]
        target = int(proba.argmax())
        a_imu, a_emg = integrated_gradients(model, x, target)
        v = int(built.valid_len[i])
        t = np.arange(v) / 100.0
        angle = knee_angle(built.imu[i, :6, :v], built.imu[i, 6:, :v])
        heat = np.abs(a_imu[:, :v]).sum(0) + np.abs(a_emg[:, :v]).sum(0)
        heat = heat / max(heat.max(), 1e-9)
        ax.imshow(
            heat[None, :],
            aspect="auto",
            cmap="Oranges",
            extent=(0, v / 100.0, angle.min() - 10, angle.max() + 10),
            alpha=0.6,
            vmin=0,
            vmax=1,
        )
        ax.plot(t, angle, color="#3C4650", lw=2)
        shares = {k: np.abs(a_imu[s, :v]).sum() for k, s in GROUPS.items()}
        shares |= {"quad EMG": np.abs(a_emg[0, :v]).sum(), "ham EMG": np.abs(a_emg[1, :v]).sum()}
        tot = sum(shares.values())
        top = sorted(shares.items(), key=lambda kv: -kv[1])[:3]
        ax.set_title(
            f"{LABELS[int(built.label[i])]} (subject {int(built.subject[i])}) -> predicted "
            f"{LABELS[target]} ({proba[target]:.0%})\nmain evidence: "
            + ", ".join(f"{k} {w / tot:.0%}" for k, w in top),
            fontsize=10,
            loc="left",
        )
        ax.set_ylabel("knee (deg)")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.suptitle(
        "Where the network looks: integrated-gradient attribution (orange) over the knee angle",
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def main(model_dir: Path = Path("runs/final/cnn_brace")) -> None:
    import json

    model = CNNClassifier.load(model_dir / "model.pt")
    built = Built.load(Path("data/processed/kneepad_brace.npz"))
    val = json.loads((model_dir / "calibration.json").read_text())["val_subjects"]
    picks = []
    for label in (4, 5, 1, 8):  # one error per row, on subjects the model did not train on
        idx = np.flatnonzero((built.label == label) & np.isin(built.subject, val))
        if idx.size == 0:
            continue
        x = Inputs.from_built(built, idx)
        p = mask_to_exercise(model.predict_proba(x), built.label[idx] // 3)[:, label]
        picks.append(int(idx[np.argsort(p)[len(p) // 2]]))  # a typical case, not the best
    fig = figure(model, built, picks)
    out = Path("reports/figures/04_attributions.png")
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
