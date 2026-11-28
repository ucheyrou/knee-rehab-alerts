"""Result figures (model comparison, leakage, ablations, calibration, alerts, external data).

Every function reads the files written by ``run``, ``report`` and ``external`` and returns a
Figure, or ``None`` after printing a note when its inputs are missing (experiments may still
be running). Same style as :mod:`knee_rehab_alerts.viz`: the title states the takeaway, the
subtitle says what is plotted.

Usage: ``uv run python -m knee_rehab_alerts.figures``
"""

from __future__ import annotations

import json
import textwrap
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

from knee_rehab_alerts.calibration import expected_calibration_error
from knee_rehab_alerts.evaluate import CORRECT_OF_EXERCISE, mask_to_exercise, summarize
from knee_rehab_alerts.viz import (
    CORRECT,
    ERROR_A,
    ERROR_B,
    INK,
    MUTED,
    _style,
)

RESULTS = Path("reports/results")
OOF = Path("runs/oof")
EXTERNAL_ROWS = Path("runs/external_phytmo_rows.npz")
OUT = Path("reports/figures")

EXERCISES = ("squat", "extension", "gait")
EXERCISE_NAMES = {"squat": "Squat", "extension": "Seated knee extension", "gait": "Gait"}
# One colour per exercise, reused by every figure that splits results by exercise.
EXERCISE_COLOURS = {"squat": ERROR_B, "extension": ERROR_A, "gait": "#009E73"}
EXERCISE_MARKERS = {"squat": "o", "extension": "s", "gait": "D"}
BAR = "#9CA3AF"  # neutral bar colour
BAR_HIGHLIGHT = ERROR_B


def _headline(fig: Figure, title: str, subtitle: str = "", bottom: float = 0.0) -> None:
    """Takeaway title + subtitle, wrapped to the figure width; the plot area is shrunk to fit.

    Same look as :func:`knee_rehab_alerts.viz._headline`, but long titles wrap instead of
    running off narrow figures.
    """
    width, height = fig.get_size_inches()
    title_lines = textwrap.wrap(title, int(width * 7.6))
    sub_lines = textwrap.wrap(subtitle, int(width * 10.5)) if subtitle else []
    y = 1 - 0.08 / height
    fig.text(0.01, y, "\n".join(title_lines), ha="left", va="top", fontsize=15, fontweight="bold")
    block = 0.08 + 0.27 * len(title_lines)
    if sub_lines:
        fig.text(
            0.01,
            1 - (block + 0.05) / height,
            "\n".join(sub_lines),
            ha="left",
            va="top",
            fontsize=10.5,
            color=MUTED,
        )
        block += 0.05 + 0.19 * len(sub_lines)
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - (block + 0.12) / height - bottom))


def _skip(figure: str, reason: str) -> None:
    print(f"[skip] {figure}: {reason}")


def _load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _load_oof(name: str) -> dict[str, np.ndarray] | None:
    path = OOF / f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _ensemble_summary() -> dict | None:
    """Result of the CNN + MiniRocket ensemble: the JSON if present, else from the OOF files."""
    saved = _load("ensemble_cnn_minirocket_brace_loso_s0")
    if saved is not None:
        return saved
    zs = [_load_oof(n) for n in ("cnn_brace_loso_s0", "minirocket_brace_loso_s0")]
    if any(z is None for z in zs):
        return None
    proba = np.mean([z["proba"] for z in zs], axis=0)
    tested = ~np.isnan(proba).any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return summarize(zs[0]["label"][tested], proba[tested], zs[0]["subject"][tested])


def _f1_rows(ax, rows: list[tuple[str, dict, str]], reference: float | None = None) -> None:
    """Horizontal macro-F1 bars (top to bottom) with per-exercise markers on the same row."""
    y = np.arange(len(rows))[::-1]
    for yi, (_, result, colour) in zip(y, rows, strict=True):
        ax.barh(yi, result["macro_f1"], height=0.55, color=colour, zorder=2)
        ax.text(
            0.015,
            yi,
            f"{result['macro_f1']:.2f}",
            ha="left",
            va="center",
            color="white",
            fontsize=10.5,
            fontweight="bold",
            zorder=4,
        )
        for ex in EXERCISES:
            ax.scatter(
                result["macro_f1_per_exercise"][ex],
                yi,
                marker=EXERCISE_MARKERS[ex],
                s=48,
                color=EXERCISE_COLOURS[ex],
                edgecolor="white",
                linewidth=0.9,
                zorder=5,
            )
    if reference is not None:
        ax.axvline(reference, color=INK, lw=1.2, ls="--", zorder=3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def _marker_legend(fig: Figure, reference: bool = False) -> None:
    handles = [
        Line2D(
            [],
            [],
            marker=EXERCISE_MARKERS[e],
            ls="",
            markersize=7,
            color=EXERCISE_COLOURS[e],
            markeredgecolor="white",
            label=EXERCISE_NAMES[e],
        )
        for e in EXERCISES
    ]
    if reference:
        handles.append(Line2D([], [], color=INK, ls="--", lw=1.2, label="Class prior (B0)"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        title="Marker = macro-F1 of that exercise alone",
        title_fontsize=9.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )


# --- 02: leakage -------------------------------------------------------------------------
def plot_leakage() -> Figure | None:
    pairs = [("MiniRocket", "minirocket_brace"), ("Features + GB", "features_gb_brace")]
    data = []
    for label, stem in pairs:
        rnd, loso = _load(f"{stem}_random_s0"), _load(f"{stem}_loso_s0")
        if rnd is not None and loso is not None:
            data.append((label, rnd["macro_f1"], loso["macro_f1"]))
    if not data:
        _skip("02_leakage", "no random + loso result pair found")
        return None
    with mpl.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        width = 0.34
        x = np.arange(len(data))
        for offset, idx, colour, name in (
            (-width / 2 - 0.01, 1, BAR, "Random split (same patient in train and test)"),
            (width / 2 + 0.01, 2, ERROR_B, "Leave-one-subject-out (new patient)"),
        ):
            bars = ax.bar(
                x + offset, [d[idx] for d in data], width, color=colour, label=name, zorder=2
            )
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{bar.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold",
                )
        ax.set_xticks(x, [d[0] for d in data], fontsize=12)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Macro-F1 (9 classes, exercise known)")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    gaps = " and ".join(f"{d[1] - d[2]:.2f} ({d[0]})" for d in data)
    _headline(
        fig,
        f"A random split overstates macro-F1 by {gaps}",
        "Same model, same data: only the split changes",
    )
    return fig


# --- 03: models --------------------------------------------------------------------------
def plot_models() -> Figure | None:
    spec = [
        ("B0 class prior", _load("prior_brace_loso_s0"), MUTED),
        ("B1 readable rules", _load("rules_brace_loso_s0"), BAR),
        ("B2 features + GB", _load("features_gb_brace_loso_s0"), BAR),
        ("B3 MiniRocket", _load("minirocket_brace_loso_s0"), BAR),
        ("M1 two-stream CNN", _load("cnn_brace_loso_s0"), BAR_HIGHLIGHT),
        ("M1 CNN, IMU only", _load("cnn_brace_loso_noemg_s0"), BAR_HIGHLIGHT),
        ("M1 + B3 ensemble", _ensemble_summary(), BAR_HIGHLIGHT),
    ]
    rows = [(n, r, c) for n, r, c in spec if r is not None]
    if len(rows) < 2:
        _skip("03_models", "fewer than two model results available")
        return None
    prior = next((r for n, r, _ in rows if n.startswith("B0")), None)
    best = max(rows, key=lambda r: r[1]["macro_f1"])
    with mpl.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(10.5, 5.2 + 0.25 * len(rows)), layout="constrained")
        _f1_rows(ax, rows, reference=prior["macro_f1"] if prior else None)
        ax.set_xlabel("Macro-F1, leave-one-subject-out (higher is better)")
    _marker_legend(fig, reference=prior is not None)
    chance = f" vs {prior['macro_f1']:.2f} for the class prior" if prior else ""
    _headline(
        fig,
        f"The best model ({best[0]}) reaches macro-F1 {best[1]['macro_f1']:.2f}{chance}",
        "New patients only: every score is computed on subjects the model never saw. "
        "Per-exercise scores show where each model is weak.",
        bottom=0.1,
    )
    return fig


# --- 03: ablations -----------------------------------------------------------------------
def plot_ablations() -> Figure | None:
    sensors = [
        ("Brace\n(IMU + EMG)", _load("minirocket_brace_loso_s0"), BAR_HIGHLIGHT),
        ("Brace\nIMU only", _load("minirocket_brace_loso_noemg_s0"), BAR),
        ("Both legs\n(same sensors)", _load("minirocket_brace_bilateral_loso_s0"), BAR),
        ("All 8 sensors", _load("minirocket_full_loso_s0"), BAR),
    ]
    emg = [
        ("Brace\n(IMU + EMG)", _load("cnn_brace_loso_s0"), BAR_HIGHLIGHT),
        ("Brace\nIMU only", _load("cnn_brace_loso_noemg_s0"), BAR),
    ]
    sensors = [(n, r, c) for n, r, c in sensors if r is not None]
    emg = [(n, r, c) for n, r, c in emg if r is not None]
    if len(sensors) < 2 and len(emg) < 2:
        _skip("03_ablations", "no ablation pair available yet")
        return None
    panels = [
        (rows, title)
        for rows, title in (
            (sensors, "(a) Which sensors? MiniRocket"),
            (emg, "(b) Does EMG help? CNN"),
        )
        if rows
    ]
    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(5.2 * len(panels) + 3, 5.4),
            sharex=True,
            gridspec_kw={"width_ratios": [len(p[0]) + 1.5 for p in panels]},
            layout="constrained",
        )
        axes = np.atleast_1d(axes)
        for ax, (rows, title) in zip(axes, panels, strict=True):
            _f1_rows(ax, rows)
            ax.set_title(title, fontsize=11.5)
            ax.set_xlabel("Macro-F1, leave-one-subject-out")
    _marker_legend(fig)
    deltas = []
    for name, rows in (("MiniRocket", sensors), ("CNN", emg)):
        if len(rows) >= 2:
            delta = round(rows[1][1]["macro_f1"] - rows[0][1]["macro_f1"], 2) + 0.0
            deltas.append(f"{delta:+.2f} ({name})")
    title = (
        "Dropping the EMG changes macro-F1 by " + " and ".join(deltas)
        if deltas
        else "What each sensor adds, in macro-F1"
    )
    _headline(
        fig,
        title,
        "Same model and same folds; only the input channels change. "
        "Markers show the three exercises separately.",
        bottom=0.1,
    )
    return fig


# --- 04: reliability ---------------------------------------------------------------------
def _model_oof() -> tuple[str, dict[str, np.ndarray]] | None:
    for label, name in (("CNN", "cnn_brace_loso_s0"), ("MiniRocket", "minirocket_brace_loso_s0")):
        z = _load_oof(name)
        if z is not None and "proba_cal" in z:
            return label, z
    return None


def _reliability(conf: np.ndarray, hit: np.ndarray, n_bins: int = 10):
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            xs.append(conf[m].mean())
            ys.append(hit[m].mean())
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def plot_reliability() -> Figure | None:
    found = _model_oof()
    if found is None:
        _skip("04_reliability", "no OOF file with calibrated probabilities")
        return None
    model, z = found
    tested = ~np.isnan(z["proba"]).any(axis=1) & ~np.isnan(z["proba_cal"]).any(axis=1)
    y = z["label"][tested]
    before = mask_to_exercise(z["proba"][tested], y // 3)
    after = z["proba_cal"][tested]
    curves = []
    for name, proba, colour in (
        ("Before calibration", before, ERROR_A),
        ("After temperature scaling", after, ERROR_B),
    ):
        conf = proba.max(axis=1)
        hit = proba.argmax(axis=1) == y
        ece = expected_calibration_error(proba, y)
        curves.append((name, conf, hit, ece, colour))
    with mpl.rc_context(_style()):
        fig, (ax, axh) = plt.subplots(
            2,
            1,
            figsize=(7.6, 8.6),
            gridspec_kw={"height_ratios": [4.2, 1]},
            sharex=True,
            layout="constrained",
        )
        ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.2, label="Perfectly calibrated")
        for name, conf, hit, ece, colour in curves:
            xs, ys, _ = _reliability(conf, hit)
            ax.plot(xs, ys, marker="o", ms=6, lw=2.2, color=colour, label=f"{name} (ECE {ece:.3f})")
        ax.set_ylabel("Accuracy (share of predictions that are right)")
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper left")
        ax.set_aspect("auto")
        edges = np.linspace(0, 1, 11)
        width = 0.045
        for k, (name, conf, _, _, colour) in enumerate(curves):
            counts, _ = np.histogram(conf, bins=edges)
            centres = (edges[:-1] + edges[1:]) / 2 + (k - 0.5) * width
            axh.bar(centres, counts, width=width, color=colour, label=name)
        axh.set_ylabel("Count")
        axh.set_xlabel("Confidence in the predicted label (exercise known)")
        axh.set_xlim(0, 1)
        axh.grid(axis="x", visible=False)
    ece_b, ece_a = curves[0][3], curves[1][3]
    _headline(
        fig,
        f"Temperature scaling cuts the {model}'s calibration error from {ece_b:.3f} to {ece_a:.3f}",
        "Out-of-fold, leave-one-subject-out. A point on the diagonal means: when the model says "
        "70 %, it is right 70 % of the time.",
    )
    return fig


# --- 04: alert trade-off -----------------------------------------------------------------
def plot_alert_tradeoff() -> Figure | None:
    found = _model_oof()
    if found is None:
        _skip("04_alert_tradeoff", "no OOF file with calibrated probabilities")
        return None
    model, z = found
    tested = ~np.isnan(z["proba_cal"]).any(axis=1)
    y = z["label"][tested]
    exercise = y // 3
    masked = mask_to_exercise(z["proba_cal"][tested], exercise)
    pe = 1.0 - masked[np.arange(len(y)), CORRECT_OF_EXERCISE[exercise]]
    threshold = z["threshold"][tested]
    is_error = ~np.isin(y, CORRECT_OF_EXERCISE)
    with mpl.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(8, 7.4), layout="constrained")
        ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.2)
        ax.text(0.6, 0.53, "chance", color=MUTED, fontsize=9.5, rotation=33, ha="center")
        points = []
        for e, name in enumerate(EXERCISES):
            m = exercise == e
            if is_error[m].all() or (~is_error[m]).all():
                continue
            fpr, tpr, _ = roc_curve(is_error[m], pe[m])
            auc = roc_auc_score(is_error[m], pe[m])
            alert = pe[m] >= threshold[m]
            sens = float(alert[is_error[m]].mean())
            fa = float(alert[~is_error[m]].mean())
            points.append((sens, fa))
            colour = EXERCISE_COLOURS[name]
            ax.plot(
                fpr,
                tpr,
                color=colour,
                lw=2.3,
                label=f"{EXERCISE_NAMES[name]} (AUROC {auc:.2f})",
            )
            ax.scatter(fa, sens, s=95, color=colour, edgecolor="white", linewidth=1.5, zorder=6)
        ax.set_xlabel("False-alert rate (correct repetitions that trigger an alert)")
        ax.set_ylabel("Sensitivity (errors that trigger an alert)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        handles, labels = ax.get_legend_handles_labels()
        handles.append(
            Line2D([], [], marker="o", ls="", color=INK, markeredgecolor="white", markersize=9)
        )
        labels.append("Operating point actually used")
        ax.legend(handles, labels, loc="lower right")
    if not points:
        plt.close(fig)
        _skip("04_alert_tradeoff", "no exercise with both correct and wrong examples")
        return None
    sens = np.mean([p[0] for p in points])
    fa = np.mean([p[1] for p in points])
    _headline(
        fig,
        f"At the chosen threshold the {model} catches {sens:.0%} of errors "
        f"but also alerts on {fa:.0%} of correct repetitions",
        "Alert trade-off per exercise (out-of-fold, calibrated). Dots: the threshold fixed on "
        "validation subjects to leave 90 % of correct repetitions alone.",
    )
    return fig


# --- 04: external validation -------------------------------------------------------------
def plot_external(rows_path: Path = EXTERNAL_ROWS) -> Figure | None:
    if not rows_path.exists():
        _skip("04_external_phytmo", f"{rows_path} not found (run knee_rehab_alerts.external)")
        return None
    with np.load(rows_path, allow_pickle=False) as z:
        exercise, correct, pe = z["exercise"], z["correct"].astype(bool), z["p_error"]
    panels = [("squat", "Squat"), ("knee_flex_ext", "Seated knee flexion-extension")]
    panels = [(k, t) for k, t in panels if (exercise == k).any()]
    if not panels:
        _skip("04_external_phytmo", "no known exercise in the rows file")
        return None
    bins = np.linspace(0, 1, 26)
    aurocs = []
    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(6.2 * len(panels), 5.4), sharey=True, layout="constrained"
        )
        axes = np.atleast_1d(axes)
        for ax, (key, title) in zip(axes, panels, strict=True):
            m = exercise == key
            wrong = ~correct[m]
            auc = float(roc_auc_score(wrong, pe[m]))
            aurocs.append(auc)
            for mask, colour, name in (
                (~wrong, CORRECT, "Correct repetitions"),
                (wrong, ERROR_A, "Wrong repetitions"),
            ):
                ax.hist(
                    pe[m][mask],
                    bins=bins,
                    density=True,
                    color=colour,
                    alpha=0.5,
                    edgecolor=colour,
                    linewidth=1.2,
                    label=f"{name} (n = {int(mask.sum())})",
                )
                ax.axvline(np.median(pe[m][mask]), color=colour, lw=2, ls="--")
            ax.set_title(f"{title}: AUROC {auc:.2f}", fontsize=11.5)
            ax.set_xlabel("Predicted probability of error")
            ax.set_xlim(0, 1)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
        axes[0].set_ylabel("Density")
    if max(aurocs) < 0.65:
        title = "On another lab's data and other errors, the model is barely better than chance"
    else:
        title = "On another lab's data and other errors, the model separates wrong repetitions only partly"
    _headline(
        fig,
        title,
        "PHYTMO, healthy volunteers, IMU-only CNN trained on KneE-PAD. Dashed lines: medians. "
        "AUROC 0.5 = chance, 1 = perfect.",
    )
    return fig


# --- driver ------------------------------------------------------------------------------
FIGURES = {
    "02_leakage": plot_leakage,
    "03_models": plot_models,
    "03_ablations": plot_ablations,
    "04_reliability": plot_reliability,
    "04_alert_tradeoff": plot_alert_tradeoff,
    "04_external_phytmo": plot_external,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    produced, skipped = [], []
    for name, fn in FIGURES.items():
        fig = fn()
        if fig is None:
            skipped.append(name)
            continue
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)
        produced.append(name)
        print(f"[ok] {OUT / f'{name}.png'}")
    print(f"produced: {produced or 'none'}; skipped: {skipped or 'none'}")


if __name__ == "__main__":
    main()
