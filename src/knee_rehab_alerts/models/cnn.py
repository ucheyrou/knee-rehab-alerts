"""M1: a two-stream residual 1D convolutional network (~100 k parameters).

Architecture::

    IMU (12 ch) ──► conv stem ─┐
                               ├─► concat ─► 1x1 conv ─► 4 residual blocks ─► masked mean ┐
    EMG  (2 ch) ──► conv stem ─┘             (dilation 1, 2, 4, 8,            + masked max ├─► linear ─► 9
                                              downsampling x2 after each)     + log(duration)┘

Why each piece:

- **1D convolutions** slide small filters along time and respond to local shapes (a
  velocity peak, an EMG burst); stacking them builds longer patterns. Few parameters and
  the same response wherever the pattern occurs in the window: what a 2 000-example dataset
  needs. Rejected: LSTMs (sequential, slower and fussier to train, no proven gain on 6 s
  windows) and Transformers (data-hungry; with 31 subjects they would overfit).
- **Two stems**: IMU and EMG are different physical quantities, each gets its own first
  filters before they are fused. It also lets us switch the EMG off cleanly.
- **Residual blocks**: each block learns a *correction* added to its input, which keeps
  gradients healthy and training stable.
- **Dilations + downsampling**: the receptive field grows quickly, so the last block sees a
  whole repetition with few parameters.
- **Masked pooling**: the mean and max are taken over the real samples only, never over
  the edge padding that fills short repetitions.
- **log(duration)**: the repetition length is genuine information (a partial extension is
  shorter), and the brace knows it, so the model gets it explicitly.

Training choices are documented in :class:`CNNClassifier`.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from knee_rehab_alerts.evaluate import mask_to_exercise
from knee_rehab_alerts.models import N_LABELS, Inputs
from knee_rehab_alerts.models.baselines import ChannelScaler


class ResBlock(nn.Module):
    def __init__(self, width: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.body = nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.body(x))


def _stem(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.GELU(),
    )


class TwoStreamCNN(nn.Module):
    def __init__(
        self,
        c_imu: int,
        c_emg: int,
        n_classes: int = N_LABELS,
        width: int = 48,
        kernel: int = 5,
        n_blocks: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.imu_stem = _stem(c_imu, width, 7)
        self.emg_stem = _stem(c_emg, width // 2, 7) if c_emg else None
        fused = width + (width // 2 if c_emg else 0)
        self.fuse = nn.Sequential(nn.Conv1d(fused, width, 1, bias=False), nn.BatchNorm1d(width))
        self.blocks = nn.ModuleList(ResBlock(width, kernel, 2**i, dropout) for i in range(n_blocks))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width + 1, n_classes))

    def forward(
        self,
        imu: torch.Tensor,
        emg: torch.Tensor | None,
        valid_len: torch.Tensor,
        emg_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.imu_stem(imu)
        if self.emg_stem is not None:
            e = self.emg_stem(emg)
            if emg_keep is not None:  # modality dropout: silence the whole EMG stream
                e = e * emg_keep[:, None, None]
            h = torch.cat([h, e], dim=1)
        h = F.gelu(self.fuse(h))
        length = valid_len.float()
        for block in self.blocks:
            h = F.avg_pool1d(block(h), 2, ceil_mode=True)
            length = torch.ceil(length / 2)
        t = torch.arange(h.shape[-1], device=h.device)
        mask = (t[None, :] < length[:, None]).float()[:, None, :]  # (B, 1, T)
        mean = (h * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        peak = h.masked_fill(mask == 0, float("-inf")).amax(-1)
        dur = torch.log(valid_len.float().clamp(min=1.0) / 100.0)[:, None]
        return self.head(torch.cat([mean, peak, dur], dim=1))


# ---------------------------------------------------------------- augmentation


def _rotations(n: int, max_deg: float, gen: torch.Generator, device) -> torch.Tensor:
    """n random rotation matrices of at most ``max_deg`` around random axes (Rodrigues)."""
    axis = torch.randn(n, 3, generator=gen)
    axis = axis / axis.norm(dim=1, keepdim=True)
    angle = (torch.rand(n, generator=gen) * 2 - 1) * math.radians(max_deg)
    k = torch.zeros(n, 3, 3)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)
    eye = torch.eye(3).expand(n, 3, 3)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    return (eye + s * k + (1 - c) * k @ k).to(device)


def augment(
    imu: torch.Tensor,
    emg: torch.Tensor | None,
    valid_len: torch.Tensor,
    gen: torch.Generator,
    max_rot_deg: float = 10.0,
    warp: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Physically motivated perturbations, applied in physical units (before scaling).

    - Rotating each segment's axes by up to 10° imitates a brace put on slightly askew,
      the most likely difference between the lab and a patient's home.
    - Gain changes imitate sensor calibration (IMU, ±5 %) and electrode contact (EMG, ±30 %).
    - A global time warp of ±15 % imitates a patient moving faster or slower.
    The model learns what must *not* change its answer.
    """
    b, c, length = imu.shape
    dev = imu.device
    n_seg = c // 6
    rot = _rotations(b * n_seg, max_rot_deg, gen, dev).view(b, n_seg, 3, 3)
    x = imu.view(b, n_seg, 2, 3, length)
    imu = torch.einsum("bsij,bskjl->bskil", rot, x).reshape(b, c, length)
    imu = imu * (1 + 0.05 * (2 * torch.rand(b, c, 1, generator=gen) - 1)).to(dev)
    if emg is not None:
        emg = emg * (1 + 0.3 * (2 * torch.rand(b, emg.shape[1], 1, generator=gen) - 1)).to(dev)

    factor = 1 + warp * (2 * torch.rand(1, generator=gen).item() - 1)
    new_len = round(length * factor)
    both = imu if emg is None else torch.cat([imu, emg], dim=1)
    both = F.interpolate(both, size=new_len, mode="linear", align_corners=False)
    if new_len >= length:
        both = both[..., :length]
    else:
        both = torch.cat([both, both[..., -1:].expand(-1, -1, length - new_len)], dim=-1)
    valid_len = torch.clamp(torch.round(valid_len.float() * factor), 1, length).long()
    if emg is None:
        return both, None, valid_len
    return both[:, :c], both[:, c:], valid_len


# ---------------------------------------------------------------- training


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNNClassifier:
    """Trains :class:`TwoStreamCNN` with the choices below.

    - Class-weighted cross-entropy (+ 0.05 label smoothing): classes range from 178 to 530
      examples, and the weights stop the network from ignoring the rare ones.
    - AdamW with a one-cycle learning-rate schedule: robust defaults, no tuning needed.
    - Early stopping on the *validation subjects*' macro-F1 (known exercise): we keep the
      epoch that generalises best to people the network has not trained on.
    - EMG modality dropout (p = 0.2): the network must stay useful when an electrode lifts.
    """

    def __init__(
        self,
        seed: int = 0,
        epochs: int = 60,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        patience: int = 15,
        emg_dropout: float = 0.2,
        use_augment: bool = True,
        device: str | None = None,
        **model_kwargs,
    ):
        self.seed, self.epochs, self.batch_size = seed, epochs, batch_size
        self.lr, self.weight_decay, self.patience = lr, weight_decay, patience
        self.emg_dropout = emg_dropout
        self.use_augment = use_augment
        self.device = torch.device(device) if device else pick_device()
        self.model_kwargs = model_kwargs

    # -- helpers
    def _tensors(self, x: Inputs, scale: bool = True):
        imu = torch.from_numpy(x.imu).to(self.device)
        emg = None if x.emg is None else torch.from_numpy(x.emg).to(self.device)
        return imu, emg, torch.from_numpy(x.valid_len).to(self.device)

    def _scale(self, imu, emg):
        imu = (imu - self.imu_mean_) / self.imu_std_
        if emg is not None:
            emg = (emg - self.emg_mean_) / self.emg_std_
        return imu, emg

    @torch.no_grad()
    def _logits(self, x: Inputs) -> np.ndarray:
        self.net_.eval()
        imu, emg, vl = self._tensors(x)
        out = []
        for i in range(0, len(x), 256):
            a, b = self._scale(imu[i : i + 256], None if emg is None else emg[i : i + 256])
            out.append(self.net_(a, b, vl[i : i + 256]).float().cpu())
        return torch.cat(out).numpy()

    # -- API
    def fit(self, train: Inputs, y: np.ndarray, val: Inputs, y_val: np.ndarray) -> CNNClassifier:
        from sklearn.metrics import f1_score

        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        dev = self.device

        s_imu = ChannelScaler().fit(train.imu)
        self.imu_mean_ = torch.tensor(s_imu.mean_, dtype=torch.float32, device=dev)
        self.imu_std_ = torch.tensor(s_imu.std_, dtype=torch.float32, device=dev)
        c_emg = 0
        if train.emg is not None:
            s_emg = ChannelScaler().fit(train.emg)
            self.emg_mean_ = torch.tensor(s_emg.mean_, dtype=torch.float32, device=dev)
            self.emg_std_ = torch.tensor(s_emg.std_, dtype=torch.float32, device=dev)
            c_emg = train.emg.shape[1]

        self.net_ = TwoStreamCNN(train.imu.shape[1], c_emg, **self.model_kwargs).to(dev)
        counts = np.bincount(y, minlength=N_LABELS).astype(np.float32)
        weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / N_LABELS, 0.0)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, device=dev), label_smoothing=0.05
        )
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = math.ceil(len(train) / self.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=self.epochs * steps
        )

        imu, emg, vl = self._tensors(train)
        yt = torch.from_numpy(y).to(dev)
        best, best_state, since = -1.0, None, 0
        self.history_ = []
        for epoch in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(train), generator=gen).to(dev)
            for i in range(0, len(train), self.batch_size):
                idx = perm[i : i + self.batch_size]
                a, b, v = imu[idx], None if emg is None else emg[idx], vl[idx]
                if self.use_augment:
                    a, b, v = augment(a, b, v, gen)
                a, b = self._scale(a, b)
                keep = None
                if b is not None:
                    keep = (torch.rand(len(idx), generator=gen) > self.emg_dropout).float()
                    keep = keep.to(dev)
                loss = loss_fn(self.net_(a, b, v, keep), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()

            proba = mask_to_exercise(_softmax(self._logits(val)), y_val // 3)
            score = f1_score(y_val, proba.argmax(1), average="macro")
            self.history_.append((epoch, loss.item(), float(score)))
            if score > best:
                best, best_state, since = score, copy.deepcopy(self.net_.state_dict()), 0
            else:
                since += 1
                if since >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_val_f1_ = best
        return self

    def predict_proba(self, x: Inputs) -> np.ndarray:
        return _softmax(self._logits(x))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net_.parameters())

    # -- persistence: weights and scalers only (no pickled Python objects)
    def save(self, path) -> None:
        net = self.net_
        payload = {
            "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
            "c_imu": net.imu_stem[0].in_channels,
            "c_emg": 0 if net.emg_stem is None else net.emg_stem[0].in_channels,
            "model_kwargs": self.model_kwargs,
            "imu_mean": self.imu_mean_.cpu(),
            "imu_std": self.imu_std_.cpu(),
        }
        if net.emg_stem is not None:
            payload |= {"emg_mean": self.emg_mean_.cpu(), "emg_std": self.emg_std_.cpu()}
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> CNNClassifier:
        payload = torch.load(path, map_location=device, weights_only=True)
        self = cls(device=device, **payload["model_kwargs"])
        self.net_ = TwoStreamCNN(payload["c_imu"], payload["c_emg"], **payload["model_kwargs"])
        self.net_.load_state_dict(payload["state_dict"])
        self.net_.to(self.device).eval()
        self.imu_mean_, self.imu_std_ = payload["imu_mean"], payload["imu_std"]
        if payload["c_emg"]:
            self.emg_mean_, self.emg_std_ = payload["emg_mean"], payload["emg_std"]
        return self


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
