"""Plotting helpers for the exploration notebook. Every function returns a Figure.

Style
-----
One palette everywhere. "Correct" execution is a neutral dark grey; the two error classes of
each exercise take the same two colour-blind-safe colours (Okabe-Ito orange and blue), so
that "orange = first error, blue = second error" reads the same in every figure.
Library code never calls ``plt.show()``: the caller decides whether to display or save.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from knee_rehab_alerts.data.build import FS, Built
from knee_rehab_alerts.data.kneepad import EXERCISES, LABELS
from knee_rehab_alerts.signal import knee_angle

# --- palette -----------------------------------------------------------------------------
CORRECT = "#3C4650"  # neutral dark slate
ERROR_A = "#E69F00"  # Okabe-Ito orange
ERROR_B = "#0072B2"  # Okabe-Ito blue
INK = "#222222"
MUTED = "#6B7280"
GRID = "#E5E7EB"
LABEL_COLOURS: dict[int, str] = {label: (CORRECT, ERROR_A, ERROR_B)[label % 3] for label in LABELS}
EXERCISE_TITLES = {"squat": "Squat", "extension": "Seated knee extension", "gait": "Gait"}
# Unit used on the x axis of each exercise: repetitions are time-normalised, gait is not.
_NORMALISED = {"squat", "extension"}


def _style() -> dict[str, object]:
    return {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#9CA3AF",
        "axes.labelcolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "text.color": INK,
        "font.size": 11,
    }


def _pretty(label: int) -> str:
    """'extension_partial_rom' -> 'partial rom' (the exercise is given by the panel)."""
    name = LABELS[label]
    return name.split("_", 1)[1].replace("_", " ") if "_" in name else name


def _headline(fig: Figure, title: str, subtitle: str = "", top: float = 0.86) -> None:
    """Left-aligned takeaway title with a lighter subtitle; reserves room for them."""
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=15, fontweight="bold")
    if subtitle:
        fig.text(
            0.01,
            0.995 - 0.075 * 6 / fig.get_figheight(),
            subtitle,
            ha="left",
            va="top",
            fontsize=10.5,
            color=MUTED,
        )
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0, 0, 1, top))


def _knee(built: Built, i: int) -> np.ndarray:
    v = int(built.valid_len[i])
    return knee_angle(built.imu[i, :6, :v], built.imu[i, 6:, :v], fs=FS)


def _resample_pct(x: np.ndarray, n: int = 101) -> np.ndarray:
    """Time-normalise a repetition to 0-100 % of its length."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def _curves(built: Built, label: int, signal_of) -> tuple[np.ndarray, np.ndarray]:
    """Stack every example of ``label`` into (n, T) on a common time axis (x in % or s).

    Repetitions are time-normalised to 0-100 % of their valid length. Gait windows are
    already 6 s long, so they keep their real time axis; samples past ``valid_len`` are NaN.
    """
    idx = np.where(built.label == label)[0]
    if label // 3 in {EXERCISES.index(e) for e in _NORMALISED}:
        stack = np.stack([_resample_pct(signal_of(i)) for i in idx])
        return np.linspace(0, 100, stack.shape[1]), stack
    length = built.imu.shape[2]
    stack = np.full((len(idx), length), np.nan)
    for k, i in enumerate(idx):
        s = signal_of(i)
        stack[k, : len(s)] = s
    return np.arange(length) / FS, stack


def _median_band(ax, x, stack, colour, label) -> None:
    q1, med, q3 = np.nanpercentile(stack, [25, 50, 75], axis=0)
    ax.fill_between(x, q1, q3, color=colour, alpha=0.18, lw=0)
    ax.plot(x, med, color=colour, lw=2.4, label=label)


def _by_class_panels(
    built: Built, ylabel_rows: list[str], row_signals: list
) -> tuple[Figure, np.ndarray]:
    n_rows = len(row_signals)
    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(
            n_rows, 3, figsize=(15, 4.6 * n_rows + 0.6), sharey="row", layout="constrained"
        )
    axes = np.asarray(axes).reshape(n_rows, 3)
    for r, signal in enumerate(row_signals):
        for c, exercise in enumerate(EXERCISES):
            ax = axes[r, c]
            for label in range(3 * c, 3 * c + 3):
                x, stack = _curves(built, label, lambda i, s=signal: s(built, i))
                _median_band(ax, x, stack, LABEL_COLOURS[label], f"{_pretty(label)}")
            if r == 0:
                ax.set_title(EXERCISE_TITLES[exercise])
            if c == 0:
                ax.set_ylabel(ylabel_rows[r])
            if r == n_rows - 1:
                ax.set_xlabel(
                    "Repetition progress (%)" if exercise in _NORMALISED else "Time in window (s)"
                )
            else:
                ax.tick_params(labelbottom=False)
            ax.set_xlim(x[0], x[-1])
    return fig, axes


def _legend_below(fig: Figure, axes: np.ndarray) -> None:
    """One legend per column, under the bottom row, so it never covers a curve."""
    for c in range(axes.shape[1]):
        ax = axes[-1, c]
        handles, labels = axes[0, c].get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=3,
            columnspacing=1.0,
            handlelength=1.4,
            handletextpad=0.5,
        )


# --- figures -----------------------------------------------------------------------------
def plot_class_counts(built: Built) -> Figure:
    counts = np.bincount(built.label, minlength=len(LABELS))
    correct_share = counts[[0, 3, 6]].sum() / counts.sum()
    with mpl.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
        width = 0.26
        for j in range(3):
            labels = [3 * e + j for e in range(3)]
            bars = ax.bar(
                np.arange(3) + (j - 1) * (width + 0.02),
                counts[labels],
                width,
                color=[LABEL_COLOURS[label] for label in labels],
            )
            for bar, label in zip(bars, labels, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 6,
                    f"{counts[label]}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    -8,
                    _pretty(label).replace(" ", "\n"),
                    ha="center",
                    va="top",
                    fontsize=9.5,
                    color=INK,
                    linespacing=1.1,
                )
        ax.set_xticks(np.arange(3), [EXERCISE_TITLES[e] for e in EXERCISES])
        ax.tick_params(axis="x", length=0, pad=42, labelsize=12)
        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Examples (count)")
        ax.set_ylim(0, counts.max() * 1.12)
    _headline(
        fig,
        f"Correct execution is only {correct_share:.0%} of the {counts.sum():,} examples",
        "Squat and extension: one example per repetition. Gait trials are cut into 6 s "
        "windows with a 1 s hop, so one walk gives many examples.",
        top=0.88,
    )
    return fig


def plot_subject_class_matrix(built: Built) -> Figure:
    subjects = np.unique(built.subject)
    mat = np.zeros((len(subjects), len(LABELS)), dtype=int)
    for r, s in enumerate(subjects):
        mat[r] = np.bincount(built.label[built.subject == s], minlength=len(LABELS))
    squat_only = [int(s) for s, row in zip(subjects, mat, strict=True) if row[3:].sum() == 0]
    with mpl.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(11, 0.3 * len(subjects) + 2.6), layout="constrained")
        shown = np.ma.masked_equal(mat, 0)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#F3F4F6")
        im = ax.imshow(shown, aspect="auto", cmap=cmap, vmin=0, vmax=mat.max() * 1.25)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                dark = v > 0.6 * mat.max()
                ax.text(
                    c,
                    r,
                    str(v) if v else "-",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else (INK if v else "#9CA3AF"),
                )
        ax.set_xticks(
            range(len(LABELS)), [_pretty(label) for label in LABELS], rotation=0, fontsize=9
        )
        ax.set_yticks(range(len(subjects)), [f"S{s}" for s in subjects], fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for boundary in (2.5, 5.5):
            ax.axvline(boundary, color="white", lw=4)
        for c, e in enumerate(EXERCISES):
            ax.text(
                3 * c + 1,
                -2.2,
                EXERCISE_TITLES[e],
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
            )
        ax.set_ylabel("Subject")
        cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
        cb.set_label("Examples (count)")
        cb.outline.set_visible(False)
    who = ", ".join(f"S{s}" for s in squat_only)
    _headline(
        fig,
        f"{len(squat_only)} of {len(subjects)} subjects ({who}) only did squats",
        "Examples per subject and label. Grey cells (-) are classes a subject never performed:\n"
        "a subject-wise split cannot give every class to every patient.",
        top=0.92,
    )
    return fig


def _angle_signal(built: Built, i: int) -> np.ndarray:
    return _knee(built, i)


def _emg_signal(channel: int, built: Built | None = None):
    """Per-example EMG getter; with ``built`` given, returns a function of the index only."""

    def f(b: Built, i: int) -> np.ndarray:
        return b.emg[i, channel, : int(b.valid_len[i])].astype(float)

    return (lambda i: f(built, i)) if built is not None else f


def median_knee_extrema(built: Built) -> dict[int, tuple[float, float]]:
    """Per label: median over examples of the (minimum, maximum) knee angle in degrees."""
    out = {}
    for label in LABELS:
        idx = np.where(built.label == label)[0]
        ext = np.array([(a.min(), a.max()) for a in (_knee(built, i) for i in idx)])
        out[label] = (float(np.median(ext[:, 0])), float(np.median(ext[:, 1])))
    return out


def plot_knee_angle_by_class(built: Built) -> Figure:
    fig, axes = _by_class_panels(built, ["Knee flexion angle (deg)"], [_angle_signal])
    for ax in axes.ravel():
        ax.axhline(0, color="#9CA3AF", lw=1, ls="--", zorder=0)
    _legend_below(fig, axes)
    ext = median_knee_extrema(built)
    _headline(
        fig,
        "Partial-range extensions never straighten the knee: median minimum "
        f"{ext[4][0]:.0f} deg vs {ext[3][0]:.0f} deg when correct",
        "Median knee angle (line) and interquartile band over examples; 0 deg = straight leg. "
        "Repetitions are time-normalised, gait windows are 6 s.",
        top=0.84,
    )
    return fig


def plot_emg_by_class(built: Built) -> Figure:
    fig, axes = _by_class_panels(
        built,
        ["Quadriceps (rectus femoris)\nenvelope (a.u.)", "Hamstrings\nenvelope (a.u.)"],
        [_emg_signal(0), _emg_signal(1)],
    )
    _legend_below(fig, axes)
    peak = {
        label: float(
            np.nanmax(np.nanmedian(_curves(built, label, _emg_signal(0, built))[1], axis=0))
        )
        for label in (3, 4)
    }
    _headline(
        fig,
        "EMG is a weaker cue than angle: partial-range extension peaks at "
        f"{peak[4]:.2f} vs {peak[3]:.2f} (correct), but most classes overlap",
        "Median EMG envelope (line) and interquartile band. Each subject's envelope is divided by "
        "their own 95th percentile (label-free): 1.0 = a high effort for that person.",
        top=0.9,
    )
    return fig


def plot_example(built: Built, index: int) -> Figure:
    """One example, signals stacked on a shared time axis (valid samples only)."""
    v = int(built.valid_len[index])
    t = np.arange(v) / FS
    label = int(built.label[index])
    angle = _knee(built, index)
    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout="constrained")
        axes[0].plot(t, angle, color=LABEL_COLOURS[label], lw=2.2)
        axes[0].axhline(0, color="#9CA3AF", lw=1, ls="--", zorder=0)
        axes[0].set_ylabel("Knee flexion\nangle (deg)")
        axes[1].plot(t, built.imu[index, 4, :v], color="#0072B2", lw=1.4, label="thigh")
        axes[1].plot(t, built.imu[index, 10, :v], color="#D55E00", lw=1.4, label="shank")
        axes[1].set_ylabel("Gyro y,\nflexion axis (deg/s)")
        axes[1].legend(loc="upper right", ncol=2)
        axes[2].plot(t, built.emg[index, 0, :v], color="#009E73", lw=1.6)
        axes[2].set_ylabel("Quadriceps\nenvelope (a.u.)")
        axes[3].plot(t, built.emg[index, 1, :v], color="#CC79A7", lw=1.6)
        axes[3].set_ylabel("Hamstrings\nenvelope (a.u.)")
        axes[3].set_xlabel("Time (s)")
        axes[3].set_xlim(0, t[-1])
    exercise, _, error = LABELS[label].partition("_")
    _headline(
        fig,
        f"One {exercise} example ({error.replace('_', ' ')}): the knee angle peaks at "
        f"{angle.max():.0f} deg and bottoms out at {angle.min():.0f} deg",
        f"Subject S{int(built.subject[index])}, {v / FS:.1f} s of signal, brace view "
        "(injured leg only).",
        top=0.89,
    )
    return fig


def plot_gait_angle_range(built: Built) -> Figure:
    """Gait windows have random phase, so the median curve is flat: compare range instead."""
    ext = {}
    for label in (6, 7, 8):
        idx = np.where(built.label == label)[0]
        a = [_knee(built, i) for i in idx]
        ext[label] = (np.array([x.min() for x in a]), np.array([x.max() for x in a]))
    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
        for ax, k, title in zip(
            axes, (0, 1), ("Minimum in window", "Maximum in window"), strict=True
        ):
            data = [ext[label][k] for label in (6, 7, 8)]
            box = ax.boxplot(
                data,
                patch_artist=True,
                widths=0.55,
                showfliers=False,
                medianprops={"color": "white", "lw": 2.2},
                whiskerprops={"color": MUTED},
                capprops={"color": MUTED},
            )
            for patch, label in zip(box["boxes"], (6, 7, 8), strict=True):
                patch.set(facecolor=LABEL_COLOURS[label], edgecolor="none")
            ax.set_xticks([1, 2, 3], [_pretty(label).replace(" ", "\n") for label in (6, 7, 8)])
            ax.set_title(title)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Knee flexion angle (deg)")
    _headline(
        fig,
        "Gait errors show up in the extremes of each 6 s window, not in the average curve",
        "Per-window minimum and maximum knee angle (box = interquartile range, whiskers = "
        "1.5 x IQR).\nGait phase is random from one window to the next, so a median curve is flat.",
        top=0.84,
    )
    return fig
