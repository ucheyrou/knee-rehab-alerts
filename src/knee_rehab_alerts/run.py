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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from knee_rehab_alerts.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    threshold_for_specificity,
)
from knee_rehab_alerts.data.build import Built
from knee_rehab_alerts.evaluate import mask_to_exercise, one_line, p_error, summarize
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
    if name in ("cnn", "cnn_noaug"):
        from knee_rehab_alerts.models.cnn import CNNClassifier

        return CNNClassifier(seed=seed, use_augment=name == "cnn")
    raise ValueError(f"unknown model {name!r}")


def folds_for(cv: str, built: Built, seed: int = 0) -> list[Fold]:
    if cv == "loso":
        return list(loso(built.subject, seed=seed))
    if cv == "group5":
        return list(group_kfold(built.subject, k=5, seed=seed))
    if cv == "random":
        return [random_split(len(built.label), seed=seed)]
    raise ValueError(f"unknown cv {cv!r}")


@dataclass
class CVResult:
    proba: np.ndarray  # (N, 9) raw out-of-fold probabilities (NaN where not tested)
    proba_cal: np.ndarray  # (N, 9) restricted to the known exercise, temperature-scaled
    threshold: np.ndarray  # (N,) alert threshold chosen on the fold's validation subjects
    temperatures: list[float]

    @property
    def tested(self) -> np.ndarray:
        return ~np.isnan(self.proba).any(axis=1)


def cross_validate(
    factory: Callable[[], object],
    built: Built,
    folds: list[Fold],
    use_emg: bool = True,
    verbose: bool = True,
    specificity_target: float = 0.9,
) -> CVResult:
    """Fit one fresh model per fold, then calibrate it on that fold's validation subjects.

    Per fold: train on the training subjects; on the validation subjects, fit the
    temperature and pick one alert threshold per exercise (leaving ``specificity_target``
    of the correct validation repetitions alert-free); then, and only then, predict the test subject.
    """
    n = len(built.label)
    res = CVResult(
        proba=np.full((n, N_LABELS), np.nan),
        proba_cal=np.full((n, N_LABELS), np.nan),
        threshold=np.full(n, np.nan),
        temperatures=[],
    )
    for k, fold in enumerate(folds):
        t0 = time.time()
        model = factory()
        train = Inputs.from_built(built, fold.train, use_emg)
        val = Inputs.from_built(built, fold.val, use_emg)
        y_val = built.label[fold.val]
        model.fit(train, built.label[fold.train], val, y_val)

        q_val = mask_to_exercise(model.predict_proba(val), y_val // 3)
        temperature = fit_temperature(q_val, y_val)
        q_val = apply_temperature(q_val, temperature)
        pe_val = p_error(q_val, y_val // 3)
        thresholds = {
            e: threshold_for_specificity(
                pe_val[y_val // 3 == e],
                ~np.isin(y_val[y_val // 3 == e], [0, 3, 6]),
                specificity_target,
            )
            for e in range(3)
        }

        y_test = built.label[fold.test]
        p_test = model.predict_proba(Inputs.from_built(built, fold.test, use_emg))
        res.proba[fold.test] = p_test
        res.proba_cal[fold.test] = apply_temperature(
            mask_to_exercise(p_test, y_test // 3), temperature
        )
        res.threshold[fold.test] = [thresholds[e] for e in y_test // 3]
        res.temperatures.append(temperature)
        if verbose:
            print(
                f"  fold {k + 1}/{len(folds)} {fold.name}: {time.time() - t0:.1f}s "
                f"T={temperature:.2f}",
                flush=True,
            )
    return res


def operating_point(y: np.ndarray, proba_cal: np.ndarray, threshold: np.ndarray) -> dict:
    """Alert metrics at the thresholds chosen on validation subjects (what a user would get)."""
    exercise = y // 3
    is_error = ~np.isin(y, [0, 3, 6])
    alert = p_error(proba_cal, exercise) >= threshold
    out = {}
    for e, name in enumerate(("squat", "extension", "gait")):
        m = exercise == e
        tp, fp = (alert & is_error & m).sum(), (alert & ~is_error & m).sum()
        out[name] = {
            "sensitivity": float((alert & is_error & m).sum() / max((is_error & m).sum(), 1)),
            "specificity": float((~alert & ~is_error & m).sum() / max((~is_error & m).sum(), 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "alert_rate_on_correct_reps": float(fp / max((~is_error & m).sum(), 1)),
        }
    out["mean"] = {k: float(np.mean([out[n][k] for n in out])) for k in out["squat"]}
    return out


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
        res = cross_validate(
            lambda: make_model(args.model, args.seed),
            built,
            folds,
            use_emg,
        )
        t = res.tested
        y = built.label[t]
        summary = summarize(y, res.proba[t], built.subject[t])
        raw = mask_to_exercise(res.proba[t], y // 3)
        summary["calibration"] = {
            "temperature_median": float(np.median(res.temperatures)),
            "ece_before": expected_calibration_error(raw, y),
            "ece_after": expected_calibration_error(res.proba_cal[t], y),
        }
        summary["operating_point"] = operating_point(y, res.proba_cal[t], res.threshold[t])
    runtime = time.time() - t0

    summary["config"] = vars(args) | {"data": str(args.data), "use_emg": use_emg}
    summary["runtime_s"] = round(runtime, 1)
    out = Path("reports/results") / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    oof = Path("runs/oof") / f"{name}.npz"
    oof.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof,
        proba=res.proba,
        proba_cal=res.proba_cal,
        threshold=res.threshold,
        label=built.label,
        subject=built.subject,
        trial_uid=built.trial_uid,
    )
    op = summary["operating_point"]["mean"]
    print(
        f"{name}: {one_line(summary)} | at val threshold: sens {op['sensitivity']:.2f} "
        f"prec {op['precision']:.2f} | ECE {summary['calibration']['ece_before']:.3f}"
        f"->{summary['calibration']['ece_after']:.3f}  ({runtime:.0f}s) -> {out}"
    )


if __name__ == "__main__":
    main()
