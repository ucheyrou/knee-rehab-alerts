"""Knee Rehab Alerts: a small demo of exercise-error detection from a knee brace's sensors.

Self-contained on purpose (numpy, onnxruntime, matplotlib, gradio only), so that the Space
stays light: the few functions of the research package that the app needs are re-implemented
below and cite where they come from.
"""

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


def make_figure(index: int, use_emg: bool) -> Figure:
    n = int(EX["valid_len"][index])
    imu = EX["imu"][index, :, :n].astype(np.float32)
    emg = EX["emg"][index, :, :n].astype(np.float32)
    t = np.arange(n) / FS
    angle = knee_angle(imu[:6], imu[6:12])

    fig = Figure(figsize=(8, 5.2), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True, height_ratios=(3, 2))
    ax1.plot(t, angle, color="#1f4e79", lw=2)
    ax1.set_ylabel("Knee flexion (deg)")
    ax1.set_title("Knee angle from the two IMUs (0 = straight leg)", fontsize=10, loc="left")
    ax1.grid(alpha=0.25)
    ax2.plot(t, emg[0], color="#c0504d", lw=1.5, label="Quadriceps")
    ax2.plot(t, emg[1], color="#4f7f3a", lw=1.5, label="Hamstrings")
    note = "" if use_emg else " (shown for context, not used by the IMU-only model)"
    ax2.set_title("Muscle activity (EMG envelope)" + note, fontsize=10, loc="left")
    ax2.set_ylabel("Envelope (x subject's P95)")
    ax2.set_xlabel("Time (s)")
    ax2.set_xlim(0, t[-1])
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", frameon=False, ncols=2)
    return fig


def result_card(r: dict) -> str:
    base = 3 * r["exercise"]
    rows = "\n".join(
        f"| {LABEL_NAMES[base + k]} | {100 * r['proba'][k]:.1f} %"
        f"{' (predicted)' if base + k == r['pred'] else ''} |"
        for k in range(3)
    )
    if r["alert"]:
        verdict = f"### Alert\n**{r['cue']}**"
    elif r["borderline"]:
        verdict = (
            "### No alert (borderline)\nThe repetition is suspicious but below the threshold. "
            "The full system would wait for a second suspicious repetition before speaking."
        )
    else:
        verdict = "### No alert: good repetition"
    ok = "matches" if r["pred"] == r["truth"] else "differs from"
    return (
        f"**Exercise:** {EXERCISES[r['exercise']]} | **Duration:** {r['n'] / FS:.1f} s | "
        f"**Model:** {'IMU + EMG' if r['use_emg'] else 'IMU only'}\n\n"
        f"**Ground truth (annotated):** {LABEL_NAMES[r['truth']]}\n\n"
        f"**Prediction:** {LABEL_NAMES[r['pred']]} ({ok} the annotation)\n\n"
        f"| Label of this exercise | Calibrated probability |\n|---|---|\n{rows}\n\n"
        f"**p(error)** = {r['p_error']:.2f} vs alert threshold {r['threshold']:.2f} "
        f"(temperature T = {r['temperature']:.2f})\n\n{verdict}"
    )


def run(choice: int, use_emg: bool):
    index = int(choice)
    return make_figure(index, use_emg), result_card(predict(index, use_emg))


# ------------------------------------------------------------------ interface
HEADER = """# Knee Rehab Alerts

Can a knee brace tell a patient *what to fix* during a rehabilitation exercise? This demo
takes one repetition recorded with a thigh IMU, a shank IMU and two EMG envelopes
(quadriceps, hamstrings), asks a **~100k-parameter 1D CNN exported to ONNX** which of the three
labels of the exercise it is (correct, or one of two typical errors), calibrates the answer,
and shows the short cue a patient would receive.

All examples come from **subjects the model never saw in training**
([KneE-PAD](https://doi.org/10.1038/s41597-025-04963-4), CC BY 4.0). Switch EMG off to use the
IMU-only model.

> **Research code, not a medical device.** It gives no diagnosis and no medical advice.
"""

with gr.Blocks(title="Knee Rehab Alerts") as demo:
    gr.Markdown(HEADER)
    with gr.Row():
        with gr.Column(scale=1):
            example = gr.Dropdown(
                choices=[(example_title(i), i) for i in range(N_EXAMPLES)],
                value=0,
                label="Example repetition",
            )
            emg_on = gr.Checkbox(value=True, label="Use EMG")
            card = gr.Markdown()
        with gr.Column(scale=2):
            plot = gr.Plot(label="Sensor signals")
    for trigger in (example.change, emg_on.change):
        trigger(run, [example, emg_on], [plot, card])
    demo.load(run, [example, emg_on], [plot, card])

if __name__ == "__main__":
    demo.launch()
