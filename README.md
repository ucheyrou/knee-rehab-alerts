# knee-rehab-alerts

**Detecting exercise-execution errors in knee rehabilitation from a wearable brace.**
Two IMUs (thigh and shank) and two surface-EMG channels (quadriceps, hamstrings) go in; after
each repetition, a calibrated "correct / which error" comes out, turned into a short cue only
when the model is confident enough.

[![CI](https://github.com/ucheyrou/knee-rehab-alerts/actions/workflows/ci.yml/badge.svg)](https://github.com/ucheyrou/knee-rehab-alerts/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Designed for an instrumented knee brace developed as part of a startup project, trained and
evaluated on **KneE-PAD**, a public dataset of 31 patients with knee pathologies, and tested
on **PHYTMO**, a dataset from another lab. Built as a learning project: every design choice is
explained in [`docs/`](docs/).

> **Research code, not a medical device.** It gives no diagnosis and no medical advice. It
> comments on how an exercise is executed, never on the state of the knee.

![Demo: pick a repetition, see the signals, the calibrated probabilities and the cue](reports/figures/demo.gif)

---

## Results at a glance

Leave-one-subject-out over 31 patients (each patient is tested by a model that never saw
them), injured leg only, exercise known by the app. Full tables: [`reports/RESULTS.md`](reports/RESULTS.md).

| Model | Macro-F1 | Squat | Seated extension | Gait | Alert AUROC |
|---|---|---|---|---|---|
| B0 class prior (floor) | 0.216 | 0.22 | 0.18 | 0.25 | 0.43 |
| B1 readable rules (depth-2 trees) | 0.491 | 0.43 | 0.58 | 0.47 | 0.70 |
| B2 35 handcrafted features + gradient boosting | 0.631 | 0.52 | 0.75 | 0.62 | 0.82 |
| B3 MiniRocket + ridge | **0.700** | 0.60 | 0.79 | 0.71 | 0.85 |
| M1 two-stream 1D CNN (~100 k parameters) | 0.668 | 0.57 | 0.76 | 0.67 | 0.86 |
| M1 CNN, IMU only | 0.696 | 0.56 | 0.79 | 0.73 | 0.86 |
| M1 + B3 ensemble | 0.683 | 0.59 | 0.77 | 0.69 | **0.87** |

Macro-F1 is over the 3 classes of each exercise (correct, error A, error B), averaged with
equal weight per class; alert AUROC measures how well "probability of an error" separates
wrong from correct repetitions, within each exercise.

## What the experiments say

1. **A random split lies by 23 to 27 points.** The same MiniRocket model scores 0.930 with a
   random train/test split and 0.700 when whole patients are held out; gait even reaches 1.00,
   because overlapping windows of the same walk land on both sides. Every number above uses
   subject-wise splits, and a unit test guarantees no patient is on both sides.
   ![Leakage](reports/figures/02_leakage.png)
2. **The strong cheap baseline wins on classification.** MiniRocket (10 000 random
   convolutions + a linear model, 5-15 s per fold) beats the CNN on macro-F1 (0.700 vs 0.668).
   The CNN ranks repetitions slightly better for alerting (AUROC 0.864 vs 0.854), and the
   ensemble of both is best (0.874). With 2 000 repetitions, a well-chosen reference is hard
   to beat; this is the expected result, not a failure.
3. **Squat errors are the hard ones.** "Weight shifted onto the healthy leg" and "injured leg
   placed in front" barely change the injured knee's angle (peak flexion 97° / 93° / 91°);
   seated-extension errors, which change the range of motion, are much easier (0.79).
4. **More sensors buy little, and EMG buys nothing here.** Dropping the EMG leaves MiniRocket
   unchanged (0.700 vs 0.700) and even helps the CNN (0.696 vs 0.668, same alert AUROC). The
   six errors of this dataset are kinematic (range of motion, posture), which the IMUs see;
   EMG might matter for errors the dataset does not contain, such as a quadriceps that does
   not fire. The same sensors on both legs: 0.700; all 8 sensors: 0.719. The bottleneck is
   how different patients are from each other, not the number of channels.
   ![Ablations](reports/figures/03_ablations.png)
5. **Calibration matters, and so does the choice of target.** Temperature scaling cuts the
   CNN's calibration error from 0.133 to 0.049. Alert thresholds are set so that 90 % of the
   validation subjects' *correct* repetitions stay silent, a target that does not depend on
   how often errors occur (a precision target did, and collapsed to 0.18 on gait), and never
   below 0.5: no alert when the model finds the repetition more likely correct. On new
   patients, the CNN then catches 71 % of errors while 80 % of correct repetitions stay
   silent (gait 87 % / 82 %, squat only 47 % / 80 %): new patients' correct repetitions look
   less "correct" than those of the validation subjects.
   ![Alert trade-off](reports/figures/04_alert_tradeoff.png)
6. **It does not generalise to other errors or another lab.** On PHYTMO (healthy volunteers,
   other sensors, other mistakes such as "sitting down on the chair"), the IMU-only model is
   barely above chance (AUROC 0.57 squat, 0.61 seated flexion-extension). The model learnt
   KneE-PAD's six errors, not "error" in general. Data recorded with the target brace, on the
   target population, are the next step.

## How it works

```
raw KneE-PAD trial ─► canonical brace frame ─► resample (IMU 100 Hz, EMG 1 kHz) ─► causal EMG envelope
  (8 sensors)          (axes checked on data,     injured leg only: thigh IMU,       per-subject, label-free
                        left legs mirrored)        shank IMU, quad + hamstring EMG     normalisation
        │
        ▼
one repetition = 14 channels × 6 s ─► model ─► p(correct, error A, error B) ─► temperature scaling
                                                                                     │
                       cue ("Reach your toes forward until the leg is straight") ◄── threshold + 2-rep confirmation
```

The network's evidence can be inspected with integrated gradients: for a partial extension it
looks at the moment the extension stops; for hip abduction during gait, at the gyroscopes.

![Where the network looks](reports/figures/04_attributions.png)

- **Data and signals**: [`docs/learning/01-data.md`](docs/learning/01-data.md)
- **Honest evaluation** (leakage, leave-one-subject-out, metrics): [`docs/learning/02-evaluation.md`](docs/learning/02-evaluation.md)
- **Models** (MiniRocket, the CNN, augmentation, ablations): [`docs/learning/03-models.md`](docs/learning/03-models.md)
- **From scores to alerts** (calibration, thresholds, explanations, external validation): [`docs/learning/04-alerts.md`](docs/learning/04-alerts.md)
- **The original plan and its rationale**: [`docs/00-project-plan.md`](docs/00-project-plan.md)

## Demo

A Gradio app runs the exported model (ONNX, 416 KB, ~0.5 ms per repetition on a laptop CPU)
on held-out repetitions, with and without EMG. It needs no PyTorch.

```bash
uv sync --extra deploy
uv run python app/app.py
```

The [`app/`](app/) folder is ready to be deployed as a Hugging Face Space. The GIF above is
recorded by [`scripts/record_demo_gif.py`](scripts/record_demo_gif.py).

## Reproduce

```bash
uv sync --group dev --all-extras    # Python 3.12, via uv
./scripts/reproduce.sh              # downloads the data, runs every experiment (~3 h on an M2)
uv run pytest                       # tests use synthetic data: no download needed
```

Datasets are downloaded and checked against their published MD5 sums; they are never
committed. PHYTMO is a 3.7 GB archive, of which only the 137 MB of lower-limb IMU files are
fetched, using HTTP range requests.

## Repository

```
src/knee_rehab_alerts/
  signal.py        canonical frame, resampling, causal EMG envelope, knee angle
  data/            KneE-PAD and PHYTMO readers, download, example builder (3 sensor views)
  splits.py        leave-one-subject-out with a leakage check
  features.py      35 handcrafted, leak-free features
  models/          baselines (prior, rules, gradient boosting, MiniRocket) and the CNN
  run.py           cross-validation + per-fold calibration -> reports/results/*.json
  calibration.py   temperature scaling, thresholds
  alert.py         alert policy and cues
  explain.py       integrated gradients
  external.py      PHYTMO validation
  export.py        ONNX export
app/               Gradio demo (onnxruntime only)
docs/              plan and learning chapters
reports/           result tables (JSON, Markdown) and figures, all regenerated by scripts
```

## Limitations

- **Population.** KneE-PAD patients are mostly older adults with osteoarthritis or meniscal
  lesions (3 ligament cases out of 31), not young athletes after ACL reconstruction.
- **Errors.** Six error types, two per exercise, defined by the dataset authors. No dynamic
  knee valgus class, although it is the key movement-quality indicator after ACL
  reconstruction.
- **Sensors.** Laboratory sensors on muscle bellies, not inside a brace; the "quadriceps"
  EMG is the rectus femoris. Rotation augmentation imitates brace misplacement but cannot
  replace real brace data.
- **Small data.** 31 subjects: every result has a wide spread from one patient to another
  (per-patient balanced accuracy from 0.25 to 0.88 for the CNN).
- **No hyper-parameter search.** All settings were fixed in advance; the few variants tried
  are all reported.

## Data and credits

- **KneE-PAD**: Kasnesis P. et al., *A Knee Rehabilitation Exercises Dataset for Postural
  Assessment using Wearable Devices*, Scientific Data 12, 610 (2025),
  [doi:10.1038/s41597-025-04963-4](https://doi.org/10.1038/s41597-025-04963-4); data
  [doi:10.5281/zenodo.12112951](https://doi.org/10.5281/zenodo.12112951), CC BY 4.0.
- **PHYTMO**: García-de-Villa S. et al., *A database of physical therapy exercises with
  variability of execution collected by wearable sensors*, Scientific Data 9, 266 (2022),
  [doi:10.1038/s41597-022-01387-2](https://doi.org/10.1038/s41597-022-01387-2); data
  [doi:10.5281/zenodo.6319979](https://doi.org/10.5281/zenodo.6319979), CC BY 4.0.
- **MiniRocket**: Dempster A., Schmidt D. F., Webb G. I., KDD 2021, via
  [aeon](https://www.aeon-toolkit.org/).

Code under the [MIT License](LICENSE).
