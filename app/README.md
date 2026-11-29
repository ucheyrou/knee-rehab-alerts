---
title: Knee Rehab Alerts
emoji: 🦵
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
---

# Knee Rehab Alerts (demo)

Interactive demo of a research project on detecting exercise-execution errors in knee
rehabilitation from a brace: a thigh IMU, a shank IMU and two EMG envelopes (quadriceps,
hamstrings). Pick a repetition (squat, seated knee extension or gait), and the app shows the
knee angle and muscle activity, the calibrated probability of each label of the exercise, and
the short cue a patient would hear when the model is confident enough that something is wrong.

The verdict is a colour: **green** (good repetition), **red** (error detected, with the cue) or
**amber** (suspicious: the full system would wait for a second repetition). On the knee-angle
plot, a **green band** shows what a correct repetition looks like (the interquartile range of
correct repetitions of the training subjects, stretched to this repetition's duration; for gait,
the typical lowest and highest knee angle), and orange shading marks where the model found its
evidence (integrated gradients) when the verdict is red or amber.

The model is a ~100k-parameter two-stream 1D CNN, exported to ONNX and run with
`onnxruntime` (no PyTorch needed). Two models are included: IMU + EMG, and IMU only (toggle
"Use EMG"). Probabilities are temperature-scaled, and each exercise's alert threshold lets at
most 10 % of correct repetitions of the validation subjects raise an alert.

**Research code, not a medical device.** It provides no diagnosis and no medical advice.

## Data

The example repetitions come from the **KneE-PAD** dataset, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> Kasnesis, P. et al. KneE-PAD dataset. *Scientific Data* (2025).
> doi:[10.1038/s41597-025-04963-4](https://doi.org/10.1038/s41597-025-04963-4)
> (data: [Zenodo 10.5281/zenodo.12112951](https://doi.org/10.5281/zenodo.12112951))

The 12 examples (`examples.npz`) are a small, resampled and preprocessed excerpt (stored as
float16); all belong to subjects held out from the model's training.

## Run locally

From the repository root:

```bash
uv run python app/app.py
```

or, without the research package, `pip install -r app/requirements.txt && python app/app.py`
from the `app/` folder.

To rebuild the assets: `uv run python -m knee_rehab_alerts.export` (ONNX models and
calibration files in `app/models/`), `uv run python app/make_examples.py`, then
`uv run python app/make_extras.py`, which builds `reference.json` (correct-repetition
reference bands, training subjects only) and `examples_heat.npz` (evidence over time for
each example and each model).
