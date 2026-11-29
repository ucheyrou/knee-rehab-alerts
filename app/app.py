"""Knee Rehab Alerts: a small demo of exercise-error detection from a knee brace's sensors.

Self-contained on purpose (numpy, onnxruntime, matplotlib, gradio, json only), so that the Space
stays light: the few functions of the research package that the app needs are re-implemented
below and cite where they come from.
"""

import html
import json
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
FS = 100.0  # Hz, sampling rate of the model inputs

# Same text as knee_rehab_alerts.data.kneepad.LABELS / knee_rehab_alerts.alert.CUES.
LABEL_NAMES = {
    0: "Squat: correct",
    1: "Squat: weight shifted onto the healthy leg",
    2: "Squat: injured leg placed forward",
    3: "Seated extension: correct",
    4: "Seated extension: partial range",
    5: "Seated extension: thigh lifted off the chair",
    6: "Gait: correct",
    7: "Gait: no full extension",
    8: "Gait: hip abduction",
}
SHORT_NAMES = {
    0: "Squat: correct",
    1: "Squat: weight shift",
    2: "Squat: injured leg forward",
    3: "Seated extension: correct",
    4: "Seated extension: partial range",
    5: "Seated extension: thigh lift",
    6: "Gait: correct",
    7: "Gait: no full extension",
    8: "Gait: hip abduction",
}
EXERCISES = ("Squat", "Seated knee extension", "Gait")
CUES = {  # knee_rehab_alerts.alert.CUES
    1: "Push the floor away evenly with both feet.",
    2: "Keep both feet side by side, hip-width apart.",
    4: "Reach your toes forward until the leg is fully straight.",
    5: "Keep the chair under your thigh the whole time.",
    7: "Let each heel strike the floor with the leg straight.",
    8: "Swing each foot straight forward, along a line.",
}
ERROR_NAMES = {  # short names of the errors, used in sentences
    1: "weight shifted onto the healthy leg",
    2: "injured leg placed forward",
    4: "partial range",
    5: "thigh lifted off the chair",
    7: "no full extension",
    8: "hip abduction",
}
# verdict -> (banner background, text, border, curve colour)
VERDICT_COLORS = {
    "alert": ("#B83227", "#FFFFFF", "#7E1F17", "#C0392B"),
    "good": ("#1E7F46", "#FFFFFF", "#145A31", "#1E8449"),
    "borderline": ("#F6B73C", "#3A2600", "#B9770E", "#D4890A"),
}
CORRECT = {0: 0, 1: 3, 2: 6}  # exercise -> its "correct" label
GREY = 0.15  # width of the "suspicious" zone below the threshold (alert.AlertPolicy)


# ------------------------------------------------------------------ model and data
def _load_model(name: str):
    sess = ort.InferenceSession(
        str(HERE / "models" / f"{name}.onnx"), providers=["CPUExecutionProvider"]
    )
    calib = json.loads((HERE / "models" / f"{name}.calibration.json").read_text())
    return sess, calib


MODELS = {True: _load_model("cnn_brace"), False: _load_model("cnn_brace_noemg")}
_z = np.load(HERE / "examples.npz")
EX = {k: _z[k] for k in _z.files}
N_EXAMPLES = len(EX["label"])
REF = json.loads((HERE / "reference.json").read_text())  # correct repetitions, training subjects
_h = np.load(HERE / "examples_heat.npz")  # integrated-gradient evidence over time, in [0, 1]
HEAT = {k: _h[k] for k in _h.files}


def example_title(i: int) -> str:
    label, subject = int(EX["label"][i]), int(EX["subject"][i])
    twin = [j for j in range(N_EXAMPLES) if EX["label"][j] == label]
    suffix = f" #{twin.index(i) + 1}" if len(twin) > 1 else ""
    return f"{SHORT_NAMES[label].replace(': ', ' — ', 1)} (subject {subject}){suffix}"


# ------------------------------------------------------------------ signal processing
def inclination(seg: np.ndarray, fs: float = FS, tau_s: float = 0.5) -> np.ndarray:
    """Complementary filter, after knee_rehab_alerts.signal.inclination.

    Axes (canonical frame): the sagittal inclination from gravity is atan2(az, -ax) and the
    angular rate is -gy. The gyroscope is trusted at short time scales, gravity at long ones.
    """
    dt = 1.0 / fs
    alpha = tau_s / (tau_s + dt)
    acc_angle = np.degrees(np.arctan2(seg[2], -seg[0]))
    rate = -seg[4]
    out = np.empty_like(acc_angle)
    out[0] = acc_angle[0]
    for t in range(1, len(out)):
        out[t] = alpha * (out[t - 1] + rate[t] * dt) + (1.0 - alpha) * acc_angle[t]
    return out


def knee_angle(thigh: np.ndarray, shank: np.ndarray) -> np.ndarray:
    """Knee flexion (deg), 0 = straight leg (knee_rehab_alerts.signal.knee_angle)."""
    return inclination(thigh) - inclination(shank)


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


# ------------------------------------------------------------------ prediction
def predict(index: int, use_emg: bool) -> dict:
    """Run one example through the chosen ONNX model and apply calibration and the alert rule."""
    sess, calib = MODELS[bool(use_emg)]
    n = int(EX["valid_len"][index])
    feed = {
        "imu": EX["imu"][index : index + 1].astype(np.float32),
        "emg": EX["emg"][index : index + 1].astype(np.float32),
        "valid_len": EX["valid_len"][index : index + 1].astype(np.int64),
    }
    feed = {i.name: feed[i.name] for i in sess.get_inputs()}  # the IMU-only model has no "emg"
    logits = sess.run(None, feed)[0][0]

    truth = int(EX["label"][index])
    exercise = truth // 3
    # Mask to the known exercise (evaluate.mask_to_exercise), then temperature scaling
    # (calibration.apply_temperature): softmax(log p / T).
    p = softmax(logits[3 * exercise : 3 * exercise + 3])
    q = softmax(np.log(np.clip(p, 1e-9, 1.0)) / calib["temperature"])
    p_err = float(1.0 - q[0])
    thr = float(calib["thresholds"][str(exercise)])
    err = int(np.argmax(q[1:])) + 1  # most likely error among the two
    pred = int(np.argmax(q))
    alert = p_err >= thr
    label_err = 3 * exercise + err
    return {
        "index": index,
        "n": n,
        "truth": truth,
        "exercise": exercise,
        "pred": 3 * exercise + pred,
        "proba": q,
        "p_error": p_err,
        "threshold": thr,
        "alert": alert,
        "borderline": (not alert) and p_err >= thr - GREY,
        "cue": CUES[label_err] if alert else None,
        "temperature": float(calib["temperature"]),
        "use_emg": bool(use_emg),
    }


def error_label(r: dict) -> int:
    """Label (0-8) of the most likely error of the exercise, whatever the verdict."""
    return 3 * r["exercise"] + 1 + int(np.argmax(r["proba"][1:]))


def verdict_kind(r: dict) -> str:
    return "alert" if r["alert"] else "borderline" if r["borderline"] else "good"


def annotation_check(r: dict) -> tuple[str, str]:
    """(category, plain-words line) comparing the verdict with the annotation."""
    truth, alert = r["truth"], r["alert"]
    if truth == CORRECT[r["exercise"]]:
        if alert:
            return "false_alert", "✗ Annotated as correct: false alert"
        if r["borderline"]:
            return "unsure", "~ Annotated as correct: the model hesitates, but stays silent"
        return "agree", "✓ Annotated as correct: the model agrees"
    name = f"Annotated as {ERROR_NAMES[truth]}"
    if not alert:
        if r["borderline"] and error_label(r) == truth:
            return "unsure", f"~ {name}: suspected, a second repetition would confirm it"
        return "missed", f"✗ {name}: missed"
    if error_label(r) == truth:
        return "agree", f"✓ {name}: the model agrees"
    return "wrong_error", f"~ {name}: right that something is wrong, wrong about what"


def banner_html(r: dict) -> str:
    kind = verdict_kind(r)
    bg, fg, soft, _ = VERDICT_COLORS[kind]
    p_err = f"{100 * r['p_error']:.0f} %"
    if kind == "alert":
        name = ERROR_NAMES[error_label(r)]
        head = f"⚠ Error detected: {name[0].upper() + name[1:]}"
        body = (
            f"<div style='font-size:21px;font-weight:600;line-height:1.25;margin:8px 0;"
            f"color:{fg} !important'>“{r['cue']}”</div>"
        )
        foot = f"Probability of an error: {p_err}"
    elif kind == "borderline":
        head = "? Suspicious"
        body = (
            f"<div style='font-size:19px;font-weight:600;line-height:1.25;margin:8px 0;"
            f"color:{fg} !important'>Most likely: {ERROR_NAMES[error_label(r)]}</div>"
        )
        foot = "The app would wait for a second suspicious repetition before speaking"
    else:
        head = "✓ Good repetition"
        body = ""
        foot = f"Probability of an error: {p_err} (alert above {100 * r['threshold']:.0f} %)"
    return (
        f"<div style='background:{bg};color:{fg};border-radius:14px;padding:16px 18px;"
        f"border:2px solid {soft};box-shadow:0 1px 4px rgba(0,0,0,.25)'>"
        # Gradio's prose styles override inherited colours: set them on every line.
        f"<div style='font-size:27px;font-weight:800;line-height:1.15;color:{fg} !important'>"
        f"{head}</div>"
        f"{body}<div style='font-size:15px;font-weight:650;opacity:.95;"
        f"margin-top:{6 if body else 8}px;color:{fg} !important'>"
        f"{foot}</div></div>"
    )


def check_html(r: dict) -> str:
    cat, text = annotation_check(r)
    colour = {"agree": "#1E8449", "wrong_error": "#B9770E", "unsure": "#B9770E"}.get(cat, "#C0392B")
    return (
        f"<div style='font-size:14px;font-weight:600;color:{colour};padding:2px 4px'>"
        f"{html.escape(text)}</div>"
    )


def bars_html(r: dict) -> str:
    base = 3 * r["exercise"]
    rows = []
    for k in range(3):
        label = base + k
        colour = "#1E8449" if k == 0 else "#E67E22"
        name = "Correct" if k == 0 else ERROR_NAMES[label].capitalize()
        top = label == r["pred"]
        weight = 800 if top else 400
        pct = 100 * r["proba"][k]
        rows.append(
            f"<div style='margin:7px 0'>"
            f"<div style='font-size:13px;font-weight:{weight};color:var(--body-text-color)'>{name}</div>"
            f"<div style='display:flex;align-items:center;gap:8px'>"
            f"<div style='flex:1;height:14px;border-radius:7px;background:rgba(128,128,128,.25)'>"
            f"<div style='width:{max(pct, 0.5):.1f}%;height:100%;border-radius:7px;background:{colour}'></div></div>"
            f"<div style='width:46px;text-align:right;font-size:13px;font-weight:{weight};"
            f"color:var(--body-text-color)'>{pct:.0f} %</div></div></div>"
        )
    return (
        "<div style='font-size:12px;color:var(--body-text-color-subdued);margin-top:6px'>"
        "Calibrated probability of each label</div>" + "".join(rows)
    )


def details_md(r: dict) -> str:
    base = 3 * r["exercise"]
    rows = "\n".join(
        f"| {LABEL_NAMES[base + k]} | {100 * r['proba'][k]:.1f} %"
        f"{' (predicted)' if base + k == r['pred'] else ''} |"
        for k in range(3)
    )
    return (
        f"**Exercise:** {EXERCISES[r['exercise']]} | **Duration:** {r['n'] / FS:.1f} s | "
        f"**Model:** {'IMU + EMG' if r['use_emg'] else 'IMU only'}\n\n"
        f"**Ground truth (annotated):** {LABEL_NAMES[r['truth']]}\n\n"
        f"| Label of this exercise | Calibrated probability |\n|---|---|\n{rows}\n\n"
        f"**p(error)** = {r['p_error']:.2f} vs alert threshold {r['threshold']:.2f} "
        f"(temperature T = {r['temperature']:.2f})"
    )


# ------------------------------------------------------------------ figure
def _title(exercise: int, angle: np.ndarray) -> str:
    if exercise == 1:
        ref_min = min(REF["extension"]["median"])
        if angle.min() - ref_min > 15:
            return (
                f"The knee never straightens: it stops at {angle.min():.0f}° "
                f"(correct: ~{ref_min:.0f}°)"
            )
    if exercise == 2:
        g = REF["gait"]
        low, high = np.percentile(angle, 2), np.percentile(angle, 98)
        if high < g["max_q25"] - 10:
            return (
                f"The knee barely bends when walking: peak {high:.0f}° "
                f"(correct: {g['max_q25']:.0f}-{g['max_q75']:.0f}°)"
            )
        if low > g["min_q75"] + 5:
            return (
                f"The knee never straightens when walking: lowest {low:.0f}° "
                f"(correct: {g['min_q25']:.0f} to {g['min_q75']:.0f}°)"
            )
        return "Knee angle over 6 seconds of walking"
    return "Knee angle during the repetition"


def make_figure(r: dict) -> Figure:
    index, use_emg, kind = r["index"], r["use_emg"], verdict_kind(r)
    n = r["n"]
    imu = EX["imu"][index, :, :n].astype(np.float32)
    emg = EX["emg"][index, :, :n].astype(np.float32)
    t = np.arange(n) / FS
    angle = knee_angle(imu[:6], imu[6:12])
    colour = VERDICT_COLORS[kind][3]

    fig = Figure(figsize=(8.2, 6.0), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True, height_ratios=(2.2, 1))
    green = "#2E9E5B"
    # What a correct repetition looks like (training subjects only).
    if r["exercise"] < 2:
        ref = REF["squat" if r["exercise"] == 0 else "extension"]
        tr = np.array(ref["t"]) * t[-1]
        ax1.fill_between(
            tr,
            ref["q25"],
            ref["q75"],
            color=green,
            alpha=0.22,
            lw=0,
            label="typical correct repetition",
        )
        ax1.plot(tr, ref["median"], color=green, ls="--", lw=1.6)
    else:
        g = REF["gait"]
        ax1.axhspan(
            g["min_q25"],
            g["min_q75"],
            color=green,
            alpha=0.22,
            lw=0,
            label="typical full extension",
        )
        ax1.axhspan(
            g["max_q25"],
            g["max_q75"],
            color="#6BBF8A",
            alpha=0.22,
            lw=0,
            label="typical peak flexion",
        )
    ax1.plot(t, angle, color=colour, lw=3, label="this repetition", solid_capstyle="round")
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi)
    ax1.set_xlim(0, t[-1])
    if kind != "good":
        heat = HEAT["heat_emg" if use_emg else "heat_imu"][index, :n].astype(np.float32)
        band = np.zeros((1, n, 4), dtype=np.float32)
        band[..., :3] = (1.0, 0.55, 0.0)
        band[..., 3] = 0.55 * heat**1.3
        ax1.imshow(
            band, extent=(0, t[-1], lo, hi), aspect="auto", zorder=0, interpolation="bilinear"
        )
        ax1.fill_between(
            [],
            [],
            [],
            color=(1.0, 0.55, 0.0),
            alpha=0.45,
            lw=0,
            label="where the model saw the error",
        )
        ax1.set_ylim(lo, hi)
        ax1.set_xlim(0, t[-1])
    ax1.set_ylabel("Knee flexion (deg)", fontsize=9)
    ax1.set_title(_title(r["exercise"], angle), fontsize=12, fontweight="bold", loc="left", pad=32)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=2,
        frameon=False,
        fontsize=8.5,
        borderaxespad=0.1,
    )
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelsize=9)

    ax2.plot(t, emg[0], color="#c0504d", lw=1.4, label="Quadriceps")
    ax2.plot(t, emg[1], color="#4f7f3a", lw=1.4, label="Hamstrings")
    note = "" if use_emg else " (not used by the IMU-only model)"
    ax2.set_title(
        "Muscle activity" + note, fontsize=9, loc="left", color="#555555" if use_emg else "#999999"
    )
    ax2.set_ylabel("EMG (a.u.)", fontsize=9)
    ax2.set_xlabel("Time (s)", fontsize=9)
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.0),
        ncols=2,
        frameon=False,
        fontsize=8,
        borderaxespad=0.1,
    )
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=9)
    return fig


def render(index: int, use_emg: bool):
    r = predict(index, use_emg)
    return make_figure(r), banner_html(r), check_html(r), bars_html(r), details_md(r)


def run(choice: int, use_emg: bool):
    return render(int(choice), use_emg)


# ------------------------------------------------------------------ interface
HEADER = """# Knee Rehab Alerts
A knee brace (two IMUs, two EMG sensors) checks each exercise repetition and tells the patient what to fix.

**Green** = good repetition · **Red** = error detected, with the cue the patient would hear · **Amber** = suspicious, the app waits for a second repetition

<small>Research code, not a medical device. Examples: held-out subjects of [KneE-PAD](https://doi.org/10.1038/s41597-025-04963-4) (CC BY 4.0).</small>
"""

with gr.Blocks(title="Knee Rehab Alerts") as demo:
    gr.Markdown(HEADER)
    with gr.Row():
        with gr.Column(scale=1):
            example = gr.Dropdown(
                choices=[(example_title(i), i) for i in range(N_EXAMPLES)],
                value=4,  # open on the clearest case: a partial-range extension
                label="Example repetition",
            )
            emg_on = gr.Checkbox(value=True, label="Use EMG")
            banner = gr.HTML()
            check = gr.HTML()
            bars = gr.HTML()
            with gr.Accordion("Technical details", open=False):
                card = gr.Markdown()
        with gr.Column(scale=2):
            plot = gr.Plot(label="Sensor signals", show_label=False)
    outputs = [plot, banner, check, bars, card]
    for trigger in (example.change, emg_on.change):
        trigger(run, [example, emg_on], outputs)
    demo.load(run, [example, emg_on], outputs)

if __name__ == "__main__":
    demo.launch()
