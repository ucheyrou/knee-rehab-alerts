# Chapter 4: From probabilities to alerts

> Learning journal, chapter 4. A classifier outputs probabilities; a patient receives (or does
> not receive) a sentence. This chapter is about everything in between, and about what
> happens when the model meets data it was not built for. Code:
> [`calibration.py`](../../src/knee_rehab_alerts/calibration.py),
> [`alert.py`](../../src/knee_rehab_alerts/alert.py),
> [`explain.py`](../../src/knee_rehab_alerts/explain.py),
> [`external.py`](../../src/knee_rehab_alerts/external.py),
> [`export.py`](../../src/knee_rehab_alerts/export.py).

**Takeaway in one line.** A threshold chosen on 4 validation subjects does not mean on a new
patient what it meant on paper: my "90 % of correct repetitions left alone" became about
80 %. Product rules, honest calibration and an external test turn a good score into something
you can describe truthfully.

## 1. Calibration: can the model's "90 %" be trusted?

Neural networks tend to say "95 %" when they are right 80 % of the time. **Temperature
scaling** (Guo et al., 2017) fixes that with one number `T`: divide the log-probabilities by
`T` and renormalise ([`apply_temperature`](../../src/knee_rehab_alerts/calibration.py)).
`T > 1` softens an overconfident model, `T < 1` sharpens an under-confident one. `T` is
fitted by minimising the negative log-likelihood on each fold's 4 **validation subjects**,
never on the test subject (chapter 2). It never changes which class wins, so macro-F1 is
untouched; only the stated confidence moves.

The metric is the **expected calibration error** (ECE): split predictions into 10 confidence
bins and average the gap between confidence and accuracy. 0 means "when it says 70 %, it is
right 70 % of the time". Medians over the 31 LOSO folds:

| Model | Median T | ECE before | ECE after |
|---|---|---|---|
| CNN | 1.55 | 0.133 | 0.049 |
| CNN, IMU only | 1.45 | 0.089 | 0.042 |
| MiniRocket | 0.65 | 0.100 | 0.033 |
| 35 features + boosting | 3.04 | 0.232 | 0.025 |

![Reliability diagram of the CNN, before and after temperature scaling](../../reports/figures/04_reliability.png)

Three things to read here:

- The CNN is **overconfident** (`T = 1.55`): before scaling, its bin around 0.75 confidence
  is right about 61 % of the time; after, the curve sits much closer to the diagonal.
- MiniRocket has `T = 0.65 < 1`. Its probabilities are a softmax of *ridge scores*, which
  are small numbers by construction, so the softmax is flat and the model is
  **under-confident**. The same recipe corrects errors in both directions.
- The boosted trees are the most overconfident (`T = 3.04`, ECE 0.232), and also the best
  corrected (0.025). Calibration is cheap and every model needs it.

## 2. The threshold story, in three iterations

The alert fires when `p_error = 1 - p(correct)` exceeds a threshold chosen per exercise on
the validation subjects. Getting that rule right took three tries, and the first two were
wrong in a useful way.

**Iteration 1: 90 % precision.** "Alert only when 90 % of alerts are justified" sounded
natural. On the validation subjects the gait threshold came out at **0.18**. Their gait was
mostly errors (subject 3 alone has 48 "no full extension" windows), so almost any threshold
reaches 90 % precision there. In the demo, this threshold raised a false alert on a correct
gait example. **Precision depends on prevalence**: it depends on how often errors occur,
which differs between my validation subjects and the next patient.

**Iteration 2: a specificity target.** "At most 10 % of the validation subjects' *correct*
repetitions may trigger an alert", i.e. the threshold is the 90th percentile of `p_error`
over the correct repetitions. This is a property of the correct repetitions alone, so it
does not depend on the error mix. That is better, but it has a weakness of its own.

**Iteration 3: a floor at 0.5.** A product rule fixed in advance, before looking at results:
*never alert when the calibrated model finds the repetition more likely correct*. It is
needed because the validation subjects had few correct gait windows (**26** for the final
model) and the model is confident on them, so the 90th percentile of their scores can fall
very low (0.14 for gait, per the docstring of
[`threshold_for_specificity`](../../src/knee_rehab_alerts/calibration.py)). A patient walking
well would then be alerted again and again.

The floor changed the numbers on the **test** subjects (LOSO, mean over the three exercises):

| Model | Specificity, no floor | Specificity, floor 0.5 | Sensitivity (unchanged) |
|---|---|---|---|
| CNN | 0.74 | 0.80 | 0.71 |
| CNN, IMU only | 0.75 | 0.84 | 0.70 |

Final operating points of the two CNNs, per exercise (sensitivity / specificity / precision,
test subjects, thresholds from the validation subjects):

| Model | Squat | Extension | Gait |
|---|---|---|---|
| CNN (IMU + EMG) | 0.47 / 0.80 / 0.71 | 0.79 / 0.79 / 0.89 | 0.87 / 0.82 / 0.94 |
| CNN, IMU only | 0.44 / 0.82 / 0.72 | 0.80 / 0.86 / 0.92 | 0.85 / 0.84 / 0.95 |

![ROC curves of the CNN per exercise, with the operating points](../../reports/figures/04_alert_tradeoff.png)

**The key lesson.** I asked for 90 % specificity on the validation subjects and got about
**80 %** on new patients. The validation subjects' correct repetitions look more "correct"
than a new person's: 4 people cannot represent the spread of 31, let alone of the next
patient. The target is a design intent, the measured number is what you report. The
squat sits on the low-sensitivity side (0.47) because its ROC curve is the weakest (AUROC
0.72): at a threshold that leaves correct squats alone, half of the errors slip through.
I chose to report that instead of lowering the threshold.

## 3. The alert policy

[`AlertPolicy`](../../src/knee_rehab_alerts/alert.py) is the last step. Two design rules:

1. **Few false alerts.** An annoyed patient stops using the app, which costs more than a
   missed error. Beyond the threshold, a **grey zone** of 0.15 below it (but never below 0.5)
   holds "suspicious" repetitions: the alert fires only if the previous repetition was
   suspicious for the **same error**. One borderline repetition stays silent; two in a row
   speak.
2. **Say what to do, not what went wrong.** Each cue points attention to an effect of the
   movement (floor, chair, foot) instead of the body. An *external focus of attention*
   improves motor learning (Gokeler et al., 2019), and no cue comments on the knee itself.
   Two examples from `CUES`:

   | Label | Cue |
   |---|---|
   | 1, squat weight shift | "Push the floor away evenly with both feet." |
   | 5, extension with thigh lifted | "Keep the chair under your thigh the whole time." |

A short state machine with no learning in it: the policy is where a product
decision should live, outside the model, where it can be read and changed.

## 4. Explanations: where does the network look?

**Integrated gradients** (Sundararajan et al., 2017) start from a neutral input (here the
training mean, which is zero after standardisation), walk in a straight line to the real
repetition, and add up the gradient of the predicted class along the path. Every input
sample receives a share of the score, and the shares sum to the score difference between the
repetition and the baseline. That **completeness** property is checked by an `assert` in
[`integrated_gradients`](../../src/knee_rehab_alerts/explain.py), so a broken
implementation fails loudly instead of drawing plausible-looking pictures.

![Integrated-gradient attribution over the knee angle, one example per error](../../reports/figures/04_attributions.png)

The four examples are typical cases (the median-scoring repetition of each error among the
validation subjects), not the best ones. What the figure shows:

- **Partial-ROM extension** (98 % predicted): the evidence peaks around the end of the
  extension, where the knee turns around at about 56 deg instead of reaching full
  extension. Main sources: shank and thigh accelerometers (34 % and 24 %).
- **Squat with weight shift** (83 %): thigh gyroscope 47 %, concentrated at the start of the
  descent and at the rise, the two moments when the thigh rotates fastest.
- **Gait with hip abduction** (97 %): shank gyroscope 36 % and thigh gyroscope 32 %,
  spread over every step, with sharp bands at foot strike.

This is a **sanity check, not a proof**: it tells me the network uses the movement and not an
artefact such as the padding. It does not say that the highlighted moment *causes* the
error; attributions depend on the baseline, and a different neutral input would shift them.

## 5. External validation on PHYTMO

The model has never seen PHYTMO (chapter 1): a different lab, other IMUs and placements,
30 **healthy** volunteers, and repetitions about twice as fast (~2 s instead of ~4 s). I use
the IMU-only CNN, since PHYTMO has no EMG. The question is binary: does `p_error` rise on the
wrong series? 0.5 is chance.

| Exercise | Repetitions | Series | AUROC per repetition | AUROC per series | Alert rate, correct / wrong |
|---|---|---|---|---|---|
| Squat | 2 670 | 216 | 0.567 | 0.575 | 0.08 / 0.09 |
| Seated flexion-extension | 3 288 | 226 | 0.611 | 0.561 | 0.19 / 0.31 |

![Distribution of p(error) on PHYTMO, correct versus wrong repetitions](../../reports/figures/04_external_phytmo.png)

This is a **negative result and I report it as such**. On squats the alert rate is the same
on correct and wrong repetitions (0.08 and 0.09): the model does not discriminate. On seated
flexion-extension there is a signal (0.19 vs 0.31), but weak.

Why a weak result is not a surprise:

- **Other errors.** PHYTMO's wrong series are mistakes such as sitting down on the chair or
  supporting the weight with the hands. The CNN learnt six specific errors, not "error".
- **Healthy volunteers.** Patients with a damaged knee move differently; a healthy person
  doing a correct squat is not what the model has seen as "correct".
- **Other sensors and placement**, so the signal is not the same physical quantity.
- **Speed.** Repetitions of ~2 s against ~4 s, outside the time-warp of +/-15 % used in training.
  Medians of `p_error` on correct squats are already 0.59, i.e. the model finds a typical
  PHYTMO squat suspicious.

**Lesson: the model learnt six specific errors, not "error".** The next step is not a bigger
network but data from the target brace on the target population. For errors nobody labelled,
**anomaly detection**, such as an autoencoder trained on correct repetitions only, is a
reasonable idea. That is future work: it is not implemented here.

## 6. Deployment

[`export.py`](../../src/knee_rehab_alerts/export.py) turns the trained model into an ONNX
graph that runs without PyTorch. The standardisation (channel mean and standard deviation) is
**inside the graph**, so the app feeds raw physical inputs (g, deg/s, normalised EMG, length)
and never needs the training statistics, which removes a classic train/serve mismatch.

| | IMU + EMG | IMU only |
|---|---|---|
| File size | 416 KB | 408 KB |
| Max logit difference vs PyTorch | ~3e-6 | ~3e-6 |
| Latency (laptop CPU) | ~0.5 ms per repetition | ~0.5 ms per repetition |

`verify` asserts that the difference stays under 1e-3 on 64 real examples, so a bad export
fails at export time. The Gradio demo in [`app/`](../../app/README.md) uses `onnxruntime`
only, with the same grey zone and cues as `alert.py`.

## 7. Lessons

| Lesson | Evidence |
|---|---|
| Calibrate before thresholding | ECE 0.133 to 0.049 (CNN); T below 1 for MiniRocket |
| Precision depends on prevalence, specificity does not | gait threshold 0.18 on mostly-wrong validation subjects |
| Fix product rules before looking at results | floor at 0.5 |
| A target set on few subjects shrinks on new ones | 90 % target, about 80 % measured |
| Explanations are checks, not proofs | completeness assert; no causal claim |
| Test on data you did not choose | PHYTMO AUROC 0.57 and 0.61 |
| Put the standardisation inside the exported graph | no train/serve mismatch |

## Check your understanding

1. Why does MiniRocket get `T = 0.65`, below 1, when the CNN gets 1.55?
2. A threshold giving 90 % precision on the validation subjects fell to 0.18 for gait. What
   was wrong, and what replaced it?
3. Why is a floor of 0.5 fixed in advance better than choosing the floor that gives the best
   test specificity?
4. On PHYTMO the squat alert rate is 0.08 on correct and 0.09 on wrong repetitions. Can I
   conclude that the model is useless for squats?

<details>
<summary>Answers</summary>

1. The CNN is overconfident, so dividing its log-probabilities by `T > 1` flattens them.
   MiniRocket's probabilities are a softmax of small ridge scores, hence already too flat
   and under-confident, so `T < 1` sharpens them. Temperature scaling corrects both
   directions.
2. Precision depends on how often errors occur. The validation subjects' gait was mostly
   errors (subject 3 alone has 48 "no full extension" windows), so a very low threshold
   still gave 90 % precision. It was replaced by a specificity target (at most 10 % of
   correct repetitions alert), which only involves correct repetitions, plus a floor of 0.5.
3. Choosing the floor on test results would be tuning on the test set, and the reported
   number would be optimistic. A rule fixed in advance ("never alert when a repetition is
   more likely correct") is a product decision, and the test then measures its effect
   honestly: specificity 0.74 to 0.80 (CNN) at unchanged sensitivity.
4. No. It shows that the model does not detect PHYTMO's errors (sitting down on the chair,
   hands supporting the weight), measured on healthy people with other sensors and twice
   the speed, and these are not the weight-shift and leg-forward errors it was trained on.
   It does not measure performance on the target patients; it does show that it cannot be
   assumed to generalise to unknown errors, which is why data from the target brace is the
   next step.

</details>

This is the last chapter written so far; the code and every number of these chapters are
reproduced by [`scripts/reproduce.sh`](../../scripts/reproduce.sh).
