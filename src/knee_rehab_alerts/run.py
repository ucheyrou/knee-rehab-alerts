"""Cross-validate a model and save its out-of-fold predictions and metrics.

Examples::

    uv run python -m knee_rehab_alerts.run --model minirocket --cv loso
    uv run python -m knee_rehab_alerts.run --model minirocket --cv random   # leakage demo
    uv run python -m knee_rehab_alerts.run --model minirocket --no-emg      # ablation

Outputs: ``reports/results/<name>.json`` (metrics, configuration, runtime, tracked by git)
and ``runs/oof/<name>.npz`` (raw out-of-fold probabilities, regenerable, not tracked).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

from knee_rehab_alerts.data.build import Built
from knee_rehab_alerts.evaluate import one_line, summarize
from knee_rehab_alerts.models import N_LABELS, Inputs
from knee_rehab_alerts.splits import Fold, group_kfold, loso, random_split


def make_model(name: str, seed: int = 0):
    if name == "prior":
        from knee_rehab_alerts.models.baselines import Prior

        return Prior()
    if name == "minirocket":
        from knee_rehab_alerts.models.baselines import MiniRocketRidge

        return MiniRocketRidge(seed=seed)
    if name in ("rules", "features_gb"):
        from knee_rehab_alerts.models import tabular

        return tabular.Rules() if name == "rules" else tabular.FeaturesGB(seed=seed)
    if name == "cnn":
        from knee_rehab_alerts.models.cnn import CNNClassifier

        return CNNClassifier(seed=seed)
    raise ValueError(f"unknown model {name!r}")


def folds_for(cv: str, built: Built, seed: int = 0) -> list[Fold]:
    if cv == "loso":
        return list(loso(built.subject, seed=seed))
    if cv == "group5":
        return list(group_kfold(built.subject, k=5, seed=seed))
    if cv == "random":
        return [random_split(len(built.label), seed=seed)]
    raise ValueError(f"unknown cv {cv!r}")


def cross_validate(
    factory: Callable[[], object],
    built: Built,
    folds: list[Fold],
    use_emg: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fresh model per fold; return out-of-fold probabilities and a tested-mask."""
    proba = np.full((len(built.label), N_LABELS), np.nan)
    for k, fold in enumerate(folds):
        t0 = time.time()
        model = factory()
        train = Inputs.from_built(built, fold.train, use_emg)
        val = Inputs.from_built(built, fold.val, use_emg)
        model.fit(train, built.label[fold.train], val, built.label[fold.val])
        proba[fold.test] = model.predict_proba(Inputs.from_built(built, fold.test, use_emg))
        if verbose:
            print(f"  fold {k + 1}/{len(folds)} {fold.name}: {time.time() - t0:.1f}s", flush=True)
    tested = ~np.isnan(proba).any(axis=1)
    return proba, tested


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate one model.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--view", default="brace")
    parser.add_argument("--cv", default="loso", choices=["loso", "group5", "random"])
    parser.add_argument("--no-emg", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    use_emg = not args.no_emg
    name = args.name or "_".join(
        [args.model, args.view, args.cv] + ([] if use_emg else ["noemg"]) + [f"s{args.seed}"]
    )
    built = Built.load(args.data / f"kneepad_{args.view}.npz")
    folds = folds_for(args.cv, built, args.seed)
    print(f"{name}: {len(folds)} folds, {len(built.label)} examples", flush=True)

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        proba, tested = cross_validate(
            lambda: make_model(args.model, args.seed), built, folds, use_emg
        )
        summary = summarize(built.label[tested], proba[tested], built.subject[tested])
    runtime = time.time() - t0

    summary["config"] = vars(args) | {"data": str(args.data), "use_emg": use_emg}
    summary["runtime_s"] = round(runtime, 1)
    out = Path("reports/results") / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    oof = Path("runs/oof") / f"{name}.npz"
    oof.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(oof, proba=proba, tested=tested, label=built.label, subject=built.subject)
    print(f"{name}: {one_line(summary)}  ({runtime:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
