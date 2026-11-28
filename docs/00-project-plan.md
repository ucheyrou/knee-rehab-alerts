# Project plan: an exercise-execution error detector for knee rehabilitation

**Status: approved on 28 November 2026.**

---

## 1. What we are building, in one sentence

> **A model that reads the signals of an instrumented knee brace (two inertial measurement
> units on the thigh and shank, and two EMG channels on the quadriceps and hamstrings) and,
> after each repetition, says "correct repetition" or "warning: you are compensating /
> incomplete range of motion / ...", together with a confidence level.**

The project is designed for an instrumented knee brace developed as part of a startup project.

What the model **does not do**, deliberately: it makes no diagnosis, it does not judge the
state of the knee, and it decides nothing about return to sport. It comments on **how an
exercise is executed**, as a physiotherapist watching the movement would. The rule is "no AI
that decides; the model only flags anomalies in execution". This is also what makes the project
publishable without regulatory ambiguity. The README carries a disclaimer: "research code, not
a medical device".

**Why this framing rather than a broader "problem detector"?** Because a learning model only
detects what it has been shown. "A problem" in the broad sense has no measurable definition.
"Weight transfer onto the healthy leg during a squat" does: we can get examples, count them,
and measure whether the model recognizes them. We widen the scope afterwards (section 6,
anomaly detection) toward errors that were never seen.

---

## 2. The problem, restated as machine learning

| Question | Chosen answer | Why |
|---|---|---|
| **What input?** | One repetition, as a multichannel time series: 12 inertial channels (accelerometer and gyroscope x 2 segments) + 2 EMG envelopes, at 100 Hz | This is what the target brace produces. A model trained on this format is directly reusable |
| **What output?** | One class among 9 (3 exercises x {correct, error A, error B}), then a derived **alert** | See below |
| **What unit?** | **The repetition**, not an arbitrary sliding window | The patient gets feedback after each repetition, right away. An alert in the middle of a movement is unreadable |
| **What kind of task?** | **Supervised classification** first, **anomaly detection** second (bonus) | Labeled errors are available: this is the simplest and most measurable case. Anomaly detection comes second, for unknown errors |

**The "exercise mask" trick.** In real use, the application knows which exercise the patient is
doing, since it is the one guiding them. The model is therefore trained on all 9 classes, but at
inference time we keep only the 3 classes of the current exercise and renormalize the
probabilities. General lesson: **use in production all the information you already have**,
rather than asking the model to guess what you know.

---

## 3. The data: the most important choice of the project

A model is only as good as its data. So we looked for a **real, public, labeled dataset whose
sensors resemble those of the target brace**, and checked its characteristics in the source
paper rather than from memory.

### 3.1 The main dataset: KneE-PAD (2025)

*Kasnesis et al., "A Knee Rehabilitation Exercises Dataset for Postural Assessment using
Wearable Devices", Scientific Data, 2025. Paper DOI 10.1038/s41597-025-04963-4, data on
Zenodo 10.5281/zenodo.12112951 (289 MB, CC BY 4.0 license).*

| What it contains | Detail verified in the paper |
|---|---|
| **Subjects** | 31 **patients** (not healthy volunteers miming errors), with knee conditions: meniscus, osteoarthritis, tendinitis, cruciate ligament... aged 18 to 68 |
| **Sensors** | 8 Delsys Trigno Avanti, 4 per leg: rectus femoris, hamstrings, tibialis anterior, gastrocnemius. Each = **1 EMG channel** (1,259 Hz) **+ 1 six-axis inertial unit** (148 Hz) |
| **Exercises and errors** | Squat (correct · weight transfer onto the healthy leg · injured leg placed in front); seated knee extension (correct · incomplete range of motion · thigh lifting off the chair); walking (correct · no full knee extension while walking · straight leg with hip abduction (circumduction)) |
| **Volume** | 2,086 repetitions of about 4.2 s, `.npy` files, the affected leg indicated for each subject |
| **What the paper does not do** | No classification model: it only publishes an exploratory analysis. **The rigorous benchmark remains to be done**, and that is real added value for this repository |

**Why it is the right choice:**

1. **A "brace-like subset" can be extracted.** On the affected leg: the rectus femoris sensor
   gives the thigh inertial unit and the quadriceps EMG, the hamstrings sensor gives the second
   EMG channel, and the tibialis anterior sensor gives the shank inertial unit. This yields
   **the same configuration as the brace: 2 inertial units and 2 EMG channels on a single
   leg**, which we resample to the brace's rates (100 Hz for inertial data, 1,000 Hz for raw
   EMG). The model is therefore trained for the target hardware from the start.
2. **These are real patients**, with the muscle activations of real patients. Other datasets
   have healthy people mimic errors.
3. **It allows two experiments that matter for the brace design** (section 5.3): does EMG
   really improve detection? And what is lost by instrumenting only one leg?

**Its limits, to be written plainly in the README:** the population is mostly older and
osteoarthritic, not the operated-ACL athlete the brace targets. The sensors sit on the muscle
bellies, not inside a brace. The "quadriceps" EMG is the rectus femoris, whereas the brace
targets the vasti. And above all, **there is no "dynamic valgus" class**, a key indicator in ACL
rehabilitation. v1 will detect the six errors present in the dataset, not valgus. Adding it
would require data recorded with the brace itself (section 8).

### 3.2 The external validation set: PHYTMO (2022)

*García-de-Villa et al., Scientific Data, 2022. Zenodo 10.5281/zenodo.6319979, CSV, CC BY 4.0.*

30 healthy volunteers aged 20 to 70, inertial units **on the thigh and shank at 100 Hz** (the
brace's rate), squats and knee flexion-extension, each in a correct and a faulty series, with an
optical reference. No EMG.

**What it is for: testing the model on data it has never seen**, from another lab, with other
sensors and other subjects. This is the **out-of-domain generalization** test, and it is almost
always where a model disappoints. Better to find out ourselves and write it down than to let a
reader find out. *The exact definition of PHYTMO's faulty series remains to be verified in
phase 1.*

### 3.3 What we rejected, and why

| Option | Why not (for v1) |
|---|---|
| **Video and pose estimation** (MediaPipe, phone camera) | The target device is a brace, not a camera. And filming at home raises framing, lighting and privacy problems |
| **100% synthetic data** (a simulator) | A model trained on synthetic data learns the simulator's assumptions, not reality. Useful as a complement, not as a foundation |
| **UI-PRMD** (Vicon and Kinect, 10 healthy subjects) | These are camera skeletons, not worn sensors, with only 10 subjects |
| **Recording our own data first** | The current prototype has no EMG and cannot measure valgus (IMU without magnetometer), and tens of subjects would be needed. This is phase 6, optional |

---

## 4. Pitfall number one: data leakage

This is the most important lesson of the project, and the most frequent mistake in projects
published on GitHub.

**The problem.** If all repetitions are shuffled and 80% are drawn for training and 20% for
testing, repetitions from the same person end up on both sides. The model then learns to
recognize **the person** (their way of moving, how their sensors were placed), not **the
error**. The score is excellent, and it is wrong: faced with a new patient, the model collapses.

**The rule: split by subject, never by repetition.**

- **Leave-one-subject-out (LOSO) cross-validation**: 31 folds. In each fold, one patient is held
  out entirely and the model, trained on the other 30, is evaluated on that patient. The final
  score is the mean of the 31, **with its standard deviation**: it says how much the model
  varies from one patient to another, which matters as much as the mean.
- **Hyperparameters are chosen without looking at the test patient.** Inside each fold, a few
  training subjects serve as validation (early stopping, thresholds). Otherwise we "learn" on
  the test set without knowing it.
- **An automated test checks that no subject appears on both sides.** A leak never raises a
  visible error, it just produces a score that is too good. Only a test can catch it.

**What phase 2 will show:** the same model evaluated with a random split, then a per-subject
split. The gap between the two scores is the best possible illustration of the problem, and it
will go in the README.

---

## 5. The modeling approach

```
 KneE-PAD (.npy)                                                  PHYTMO (.csv)
      │                                                                 │
      ▼                                                                 ▼
 [1] Brace-like subset: affected leg, 2 IMUs + 2 EMG         same format, no EMG
      │  resampling 100 Hz · EMG envelope · normalization               │
      ▼                                                                 │
 [2] One repetition = one tensor (14 channels x ~400 samples)           │
      │                                                                 │
      ├──► B0 majority class ─────┐                                     │
      ├──► B1 physio rules ───────┤                                     │
      ├──► B2 features + gradient boosting ─┤  LOSO, 31 folds           │
      ├──► B3 MiniRocket ─────────┤  same split for all                 │
      └──► M1 1D convolutional net┘                                     │
                     │                                                  │
                     ▼                                                  ▼
 [3] Calibration → threshold → debounce → ALERT + message   ──►  external validation
                     │
                     ▼
 [4] ONNX export · interactive demo · model card
```

### 5.1 Preprocessing

| Step | Choice | Why |
|---|---|---|
| Resampling | Inertial 148 → 100 Hz, EMG 1,259 → 1,000 Hz | The model must see the signals **in the brace's format**, not the lab's |
| EMG envelope | 20 Hz high-pass, rectification, 100 ms RMS, then 100 Hz | A standard EMG processing chain. Raw 1,000 Hz EMG is noisy and heavy, and only the envelope carries the "the muscle is working" information |
| EMG normalization | Per subject, since KneE-PAD has no reference contraction | Absolute EMG amplitude cannot be compared between people. A real device would normalize against a 3 s reference contraction; we approximate it with what we have |
| Inertial normalization | Statistics computed **on the training set only** | Computing the mean over the whole dataset, test set included, is a subtle leak |
| Fixed length | Crop or pad to a duration chosen from the real distribution (about 4 s) | A network needs inputs of the same size. We **do not time-normalize**, because execution speed is information |

### 5.2 The models, from simplest to most complex

**Why start with simple models?** Without a reference, a score means nothing. "85%" is excellent
if the physiotherapist rules reach 50%, and useless if they reach 84%. With 2,000 examples, a
simple model often beats deep learning: it must be verified, not assumed.

| | Model | What it teaches |
|---|---|---|
| **B0** | Majority class | The floor score. Every model must beat it, otherwise there is a bug |
| **B1** | Threshold-based physiotherapist rules: knee range of motion, thigh tilt, activation asymmetry | What we get **without AI**. Domain expertise writes these rules, and they show where simple is enough |
| **B2** | ~40 hand-crafted features (range of motion, peak velocities, jerk, EMG energy, quadriceps/hamstrings ratio) + **gradient boosting** | The classical approach. Its feature importance says **which signals carry the information** |
| **B3** | **MiniRocket** + ridge regression | The current reference for time-series classification: thousands of random convolutions and a linear classifier. Fast, very strong, and often humbling for neural networks |
| **M1** | **Residual 1D convolutional network**, ~100,000 parameters | The main model, detailed below |

**Why a 1D convolutional network for M1, and not something else:**

- **What it does.** A 1D convolution slides a small filter along time and detects local
  patterns: a velocity peak, a burst of EMG, a plateau. The following layers combine these
  patterns into longer ones, such as "a knee that does not straighten at the moment the thigh
  rises".
- **Why it fits.** It has few parameters, so it **learns from little data**. It recognizes a
  pattern wherever it falls in the repetition. It is fast, and it will run on a phone.
- **Rejected: the LSTM** (recurrent network). It processes the signal step by step, is slower to
  train and more temperamental, with no proven gain on 4 s repetitions.
- **Rejected: the Transformer.** It is data-hungry. With 31 patients it would overfit. It is a
  good tool, just not for this volume.

**Its architecture, and what each building block does:**

```
 inertial (12 channels) ──► Conv1D ─┐
                                    ├─► concatenation ─► 4 residual blocks ─► global ─► 9 classes
 EMG (2 envelopes)      ──► Conv1D ─┘      (dilations 1, 2, 4, 8)             average
```

- **Two separate inputs (inertial and EMG).** Each sensor family has its own "reading head"
  before fusion. This makes it possible to train the model to **survive a detached electrode**:
  during training, the whole EMG branch is occasionally switched off at random (*modality
  dropout*). This case happens for real with wearable EMG.
- **Residual blocks.** Each block adds a correction to its input instead of replacing it, which
  keeps training stable.
- **Dilated convolutions.** The filter "skips" samples (1, 2, 4, 8), which lets it see the whole
  repetition with very few parameters.
- **Global average then a final layer.** It summarizes the repetition into one vector. That is
  few parameters, hence little overfitting.

**Training, and why each setting:**

| Setting | Why |
|---|---|
| **Data augmentation**: noise, scaling, **small rotations of the sensor axes**, time warping | Each transformation imitates a real variation. Rotations in particular simulate a brace put on slightly crooked. We teach the model what **must not** change its answer |
| Class weighting | The classes are imbalanced (318 to 840 examples) |
| AdamW optimizer, decaying learning rate, early stopping on the inner validation set | Standard, robust settings. Originality is not the goal here |
| 3 random seeds per experiment | A 2-point gap may be pure chance. We must know that before writing it down |
| Compute on Apple-silicon (PyTorch MPS backend) | The model is small. The 31 LOSO folds fit in about an hour on a laptop |

### 5.3 Two experiments that matter for the brace design

An **ablation** means removing a part of the system to measure what it contributed.

1. **Inertial only, or inertial and EMG?** EMG is a pillar of the target brace. This test
   quantifies what it brings **to error detection**, error by error: we expect it to help mostly
   where the movement "looks right" but the muscle is not working.
2. **One leg (brace) or all eight sensors?** Can weight transfer onto the healthy leg be seen
   while instrumenting only the operated leg? The answer is a product argument, one way or the
   other.

These two tables make the difference between "yet another deep learning project" and a project
that **answers an engineering question**.

---

## 6. From score to alert: the part tutorials forget

A classifier outputs probabilities. A patient needs a sentence, at the right moment, and not too
often.

| Step | Choice | Why |
|---|---|---|
| **Calibration** | *Temperature scaling* on the validation set | A network says "95%" when it is right 80% of the time. We correct it so that 80% means 80% |
| **Alert threshold** | Chosen to target **few false alerts** (precision >= 90%, to be tuned) | An unjustified alert is annoying, and an annoyed patient drops out, while engagement is the main challenge of home rehabilitation. We prefer missing an error to crying wolf |
| **Debouncing** | Alert only if the confidence exceeds the threshold, or on 2 consecutive repetitions in the gray zone | An isolated, hesitant alert is more often noise than a real problem |
| **Message** | One short, action-oriented cue per error: "Spread your weight over both legs", "Go all the way to full extension", "Keep your thigh on the chair" | This is the external focus of attention (Gokeler 2019): say what to do, not what is wrong |
| **Explainability** | *Integrated gradients*: which sensor and which moment of the repetition triggered the alert | To check that the model looks at the right place, not at an artifact. And for the physiotherapist, later, who will want to know why |

**Bonus, if time allows: anomaly detection.** A convolutional autoencoder is trained **only on
correct repetitions**. It learns to reconstruct them, and a repetition it reconstructs poorly is
"unusual". We test it by hiding one error type during training, then checking whether it still
flags it. This answers the real original question: detecting **problems that were not listed**.

---

## 7. Evaluation: what to measure, and why not just "accuracy"

| Metric | Why |
|---|---|
| **Macro F1** (mean of each class's F1) | Overall accuracy hides rare classes. Macro F1 gives every error the same weight |
| **Confusion matrix** | It shows **which errors get confused with each other**, and that is often where the clinical interest lies |
| **Alert sensitivity and specificity** | The patient's question: "does it warn me when I make a mistake, and leave me alone when I do it right?" |
| **False alerts per session** | The product metric, the one that decides whether the application is kept |
| **Per-patient score** (spread across the 31) | A model that is good on average and useless on 5 patients is not a good model |
| **Score on PHYTMO** | Out-of-domain generalization, with no safety net |

---

## 8. Deployment and the brace

- **ONNX export**: the model becomes a file of a few hundred KB, readable from Python, iOS or
  Android. We measure its size and its compute time per repetition.
- **Interactive demo** (Gradio): pick an example repetition, see the signals, the prediction, the
  confidence and the explainability map. A GIF of the demo goes at the top of the README: it is
  what a reader looks at first.
- **Adapter to the brace.** An adapter to the brace's data format lives outside this public
  repository.
- **Phase 6, optional: real-world test with a prototype brace (IMU-only, since the prototype has
  no EMG yet).** The author and a few volunteers do the same exercises with the prototype,
  correctly and then with the errors. The model runs in inertial-only mode. This is the first
  test "from the Greek lab to a real leg". Valgus will have to wait for better orientation
  sensing.

---

## 9. The GitHub repository

```
knee-rehab-alerts/
├── README.md              the result in 30 s: GIF, score table, limits
├── MODEL_CARD.md          model card: intended use, data, performance, limits
├── pyproject.toml         dependencies, managed by uv (Python 3.12)
├── configs/               one YAML configuration per experiment
├── src/knee_rehab_alerts/
│   ├── data/              download, loading, brace-like subset, per-subject split
│   ├── features/          hand-crafted features (B2)
│   ├── models/            rules (B1), MiniRocket (B3), convolutional network (M1)
│   ├── train.py · evaluate.py · calibrate.py · alert.py · export.py
├── tests/                 including the "no subject on both sides" test
├── notebooks/             exploration and figures, narrated
├── app/                   the Gradio demo
├── reports/               JSON results and figures, regenerable
├── docs/learning/         the learning journal, one chapter per phase
└── .github/workflows/     continuous integration: lint and tests on every push
```

| Choice | Why |
|---|---|
| **Code in `src/`, notebooks to tell the story** | A notebook is perfect for exploring and showing, but poor for code that is reused and tested. The code lives in modules, the notebooks import it |
| **uv and `pyproject.toml`** | A reproducible environment in one command. The system Python (3.9) is too old, and uv provides 3.12 |
| **Data is not versioned** | A script downloads it and verifies its checksum. Git is not made for 289 MB of `.npy`, and the license requires citing the source, not copying it. Only a few credited example repetitions go into the demo |
| **Results as JSON in `reports/`**, no online tracking tool | No account to create, nothing leaves the machine. Weights & Biases remains possible later |
| **Continuous integration** | A green badge proves the code runs somewhere other than the author's laptop. Tests use a small synthetic dataset, so no download in CI |
| **MIT license** for the code | The most common for a demonstration project. The data keep their CC BY 4.0 license, cited |

---

## 10. The schedule: phases, checkpoints and division of work between agents

### 10.1 Who does what

The project uses a large model to pilot and smaller ones to execute. The split:

| Role | Model | Tasks | Why this model |
|---|---|---|---|
| **Pilot** | Opus | Architecture, per-subject split and leakage tests, evaluation protocol, model M1, calibration and alert logic, interpretation of results, **review of everything the others produce** | These are the places where a subtle error gives a result that is **wrong but plausible**. This is where reasoning matters |
| **Executors** | Sonnet | Well-specified modules: KneE-PAD and PHYTMO readers, B2 features, augmentations, figures, Gradio demo, continuous integration | Clear tasks, with an interface and tests to pass. Sonnet does it well, faster and cheaper |
| **Mechanical tasks** | Haiku | Download script, project skeleton, docstrings, formatting, lint fixes | No decision to make |

**How it works in practice.** Each agent receives a brief: what to produce, the exact interface
and the tests that must pass. Independent tasks, such as the two data readers and the figures,
run in parallel in separate copies of the repository (*worktrees*) so they do not step on each
other. Every contribution is reviewed and the tests are re-run by the pilot before integration.

The limit to know: an agent starts without the context of the conversation. The more precise the
brief, the better the result. That is why the delicate parts stay with the pilot.

### 10.2 The phases

Each phase ends with a chapter in `docs/learning/`: the concepts covered, the choices made, and
three questions to check understanding. Durations are orders of magnitude of agent work time,
not counting human review time.

| Phase | Content | What is learned | Checkpoint |
|---|---|---|---|
| **0. Setup** (~30 min) | Folder, uv, structure, lint, tests, CI, local git repository | Reproducible environment, structure of an ML project | None |
| **1. Data** (~2 h) | Download, loading, checking the volumes announced in the paper, brace-like subset, "correct vs. error" figures for each class | Know your data before modeling, sampling rates, EMG | **Author**: do the figures make sense to a physiotherapist? Domain expertise is worth more than the model's here |
| **2. Evaluation and baselines** (~2 h) | Per-subject split, leakage test, random-vs-LOSO demonstration, models B0 to B3 | Data leakage, cross-validation, metrics | **Author**: the baselines table |
| **3. Convolutional network** (~3 h, of which ~1 h compute) | M1, augmentations, LOSO, the two ablations | Convolutions, training, overfitting, ablations | **Author**: the results and what they imply for the brace design |
| **4. Alert** (~2 h) | Calibration, thresholds, debouncing, messages, explainability, test on PHYTMO | Calibration, precision-recall trade-off, generalization | None |
| **5. Publication** (~2 h) | Model card, README and figures, ONNX, demo and GIF, code review, then creation of the public repository | What makes a project readable and credible | **Author, mandatory**: the README is reviewed **before** the repository becomes public. Nothing is published without the author's go-ahead |
| *6. Real-world test (optional)* | Optional: real-world test with a prototype brace (IMU-only, since the prototype has no EMG yet) | The step from lab to real life | To be decided later |
| *Bonus* | Anomaly detection (autoencoder) | Unsupervised learning | n/a |

**What is not promised: a score.** It is not yet known what the model will reach on new
patients, and nobody knows since the paper publishes no benchmark. What is guaranteed is that
**the reported score will be honest**: unseen subjects, standard deviation published, limits
written down.

---

## 11. Decisions taken (28 Nov 2026)

- **Data:** KneE-PAD as the base, PHYTMO as external validation.
- **Context:** mentioned generically (designed for an instrumented knee brace developed as part
  of a startup project), with no name or internal detail.
- **Language:** everything in English.
- **Repository name:** `knee-rehab-alerts`.
- **Real-world bench test:** postponed (phase 6 stays optional).
- **Demo:** both local (GIF in the README) and on Hugging Face Spaces.
- **Learning material:** one chapter per phase in `docs/learning/`.

---

## Sources

- Kasnesis P. et al., *A Knee Rehabilitation Exercises Dataset for Postural Assessment using
  Wearable Devices*, Scientific Data 12, 610 (2025). doi:10.1038/s41597-025-04963-4. Data:
  doi:10.5281/zenodo.12112951. Exploration code: github.com/ounospanas/KneE-PAD
- García-de-Villa S. et al., *A database of physical therapy exercises with variability of
  execution collected by wearable sensors*, Scientific Data 9, 266 (2022).
  doi:10.1038/s41597-022-01387-2. Data: doi:10.5281/zenodo.6319979
- Vakanski A. et al., *A Data Set of Human Body Movements for Physical Rehabilitation
  Exercises*, Data 3(1), 2 (2018): UI-PRMD, rejected (section 3.3)
