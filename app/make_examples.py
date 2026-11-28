"""Build app/examples.npz: 12 KneE-PAD repetitions from subjects the final model never trained on.

Run from the project root:  uv run python app/make_examples.py

Data: KneE-PAD (Kasnesis et al., Scientific Data 2025, doi:10.1038/s41597-025-04963-4),
CC BY 4.0. Signals are stored as float16 (the demo casts them back to float32).
"""

import json
from pathlib import Path

import numpy as np

from knee_rehab_alerts.data.build import Built

ROOT = Path(__file__).resolve().parent.parent
EXTRA_LABELS = (1, 4, 7)  # a second example (another subject when possible) for these labels


def main() -> None:
    calib = json.loads((ROOT / "runs/final/cnn_brace/calibration.json").read_text())
    val_subjects = calib["val_subjects"]
    built = Built.load(ROOT / "data/processed/kneepad_brace.npz")
    is_val = np.isin(built.subject, val_subjects)
    rng = np.random.default_rng(0)

    chosen: list[int] = []
    for label in list(range(9)) + list(EXTRA_LABELS):
        pool = np.flatnonzero(is_val & (built.label == label))
        pool = np.array([i for i in pool if i not in chosen])
        used = {built.subject[i] for i in chosen if built.label[i] == label}
        fresh = np.array([i for i in pool if built.subject[i] not in used])
        pool = fresh if len(fresh) else pool
        # prefer typical durations: closest to the median valid length of that label
        med = np.median(built.valid_len[pool])
        best = pool[np.argsort(np.abs(built.valid_len[pool] - med))[:5]]
        chosen.append(int(rng.choice(best)))

    idx = np.array(chosen)
    out = ROOT / "app/examples.npz"
    np.savez_compressed(
        out,
        imu=built.imu[idx].astype(np.float16),
        emg=built.emg[idx].astype(np.float16),
        valid_len=built.valid_len[idx],
        label=built.label[idx],
        subject=built.subject[idx],
        trial_uid=built.trial_uid[idx],
    )
    print(f"{len(idx)} examples -> {out} ({out.stat().st_size / 1024:.0f} KB)")
    for i in idx:
        print(f"  label {built.label[i]} subject {built.subject[i]} len {built.valid_len[i]}")


if __name__ == "__main__":
    main()
