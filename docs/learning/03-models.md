# Chapter 3: Models, from rules to a CNN

> Learning journal, chapter 3. Chapter 2 built the ruler and four references. Here I climb
> the ladder: what does each step add, how is the neural network built, what did it buy, and
> what did the ablations teach? Code:
> [`models/baselines.py`](../../src/knee_rehab_alerts/models/baselines.py),
> [`models/tabular.py`](../../src/knee_rehab_alerts/models/tabular.py),
> [`models/cnn.py`](../../src/knee_rehab_alerts/models/cnn.py),
> [`run.py`](../../src/knee_rehab_alerts/run.py).

**Takeaway in one line.** A 101 874-parameter CNN did not beat MiniRocket on macro-F1 (0.668
vs 0.700), but it ranks alerts better (AUROC 0.864 vs 0.854), and a tiny ensemble of both is
the best ranker (0.874). On 31 subjects the honest conclusion is "comparable", not "deep
learning wins".

## 1. The ladder of references

A score is meaningless without a floor and a strong cheap baseline (chapter 2). All numbers
below are leave-one-subject-out, brace view (injured leg: 2 IMUs + 2 EMG), exercise known.
"Alert AUROC" is computed per exercise, then averaged.

| Model | What it is | Macro-F1 | Alert AUROC |
|---|---|---|---|
| B0 | class prior (the floor) | 0.216 | 0.43 |
| B1 | readable rules, depth-2 tree per exercise | 0.491 | 0.70 |
| B2 | 35 handcrafted features + histogram gradient boosting | 0.631 | 0.82 |
| B3 | MiniRocket (10 000 kernels) + ridge | 0.700 | 0.854 |
| M1 | two-stream CNN, IMU + EMG | 0.668 | 0.864 |
| M1 IMU-only | same CNN without the EMG stream | 0.696 | 0.861 |
| M1 + B3 | ensemble, mean of the two probability vectors | 0.683 | 0.874 |

![Macro-F1 by model, with the three exercises as markers](../../reports/figures/03_models.png)

Each rung answers a different question:

- **B1** asks how far four readable numbers go. The four features are `knee_min`,
  `knee_range`, `thigh_gx_range` and `quad_max`; the thresholds are learnt by a tree, not
  chosen by me. `Rules.describe()` prints them with scikit-learn's `export_text`, so the
  output reads like this (shape only, the thresholds depend on the training subjects):

  ```
  --- extension
  |--- knee_min <= <threshold>
  |   |--- quad_max <= <threshold>  ->  partial range of motion
  |   |--- quad_max >  <threshold>  ->  correct
  |--- knee_min >  <threshold>      ->  ...
  ```

  A physiotherapist can argue with that, which no other model here allows.
- **B2** asks whether combining many hand-made summaries (range, timing, smoothness, muscle
  peaks) beats four of them: +14 points.
- **B3** asks whether the full signal beats summaries: +7 more. MiniRocket needs about 5 s
  to fit per fold, so the whole 31-fold run takes under 8 minutes (455 s in
  [`minirocket_brace_loso_s0.json`](../../reports/results/minirocket_brace_loso_s0.json)),
  against about 49 minutes for the CNN (2 920 s).

## 2. The CNN, piece by piece

```
IMU (12 ch) -> conv stem ---+
                            +-> concat -> 1x1 conv -> 4 residual blocks -> masked mean + masked max
EMG  (2 ch) -> conv stem ---+     dilations 1, 2, 4, 8; average-pool x2 after each         + log(duration)
                                                                                  -> linear -> 9 logits
```

Defined in [`TwoStreamCNN`](../../src/knee_rehab_alerts/models/cnn.py). Why each piece:

| Piece | What it does | Why here |
|---|---|---|
| Two stems | IMU (12 channels, width 48) and EMG (2 channels, width 24) get their own first convolutions | Different physical quantities; also lets me switch the EMG off cleanly |
| Fusion | concatenate, then a 1x1 convolution back to width 48 | Mixes modalities per time step |
| Residual blocks (x4) | each block learns a correction added to its input: `gelu(x + body(x))` | Healthy gradients, stable training |
| Dilations 1-2-4-8 | the kernel of size 5 skips 0, 1, 3, 7 samples | Context grows exponentially with few parameters |
| Average-pool x2 | halves the time axis after each block | Later blocks see 2, 4, 8, 16 times more time per sample |
| Masked mean + max | pool over real samples only, never over padding | Short repetitions are edge-padded to 6 s (chapter 1) |
| `log(duration)` | one extra input to the linear head | A partial extension is shorter; the brace knows the duration |

Total: **101 874 parameters**, for 2 764 examples. LSTMs and Transformers were rejected in the
module docstring: slower and fussier (LSTM), data-hungry (Transformer, with 31 subjects).

### The receptive field, and a test that failed

Block `i` convolves at stride `2^i` with dilation `2^i`, twice, with kernel 5, so it adds
`2 x 4 x 4^i` samples of context: 8, 32, 128 and 512. Together that is a span of about 700
samples, so each output sees roughly **plus or minus 350 samples, plus or minus 3.5 s**.
This is what lets the last block see a whole repetition.

It also bit me. I wrote a unit test
([`test_masked_pooling_ignores_samples_beyond_the_receptive_field`](../../tests/test_cnn_external.py))
assuming that because pooling skips padded positions, changing the padding could not change
the output. It failed: a convolution near the end of the valid part still reads the padding
within 350 samples.

**Lesson: padding influences the outputs through the receptive field. It must therefore be
realistic (edge padding, "the patient holds the final position") and identical in training
and deployment.** The test now changes samples only beyond `valid_len` plus the receptive
field.

## 3. Training recipe

| Choice | Value | Why |
|---|---|---|
| Loss | class-weighted cross-entropy, label smoothing 0.05 | Classes range from 178 to 530 examples |
| Optimiser | AdamW with a one-cycle schedule, 60 epochs max | Robust defaults, no tuning with 31 subjects |
| Early stopping | validation subjects' macro-F1 (exercise known), patience 15 | Keep the epoch that generalises to unseen people |
| EMG modality dropout | p = 0.2 (the whole EMG stream is zeroed) | Must stay useful when an electrode lifts |

The final model (trained on 27 subjects, 4 held out for validation) stopped at **epoch 43**
with a validation macro-F1 of **0.714**. Training is deterministic for a given seed:
retraining reproduced that 0.714 and the calibration temperature of 1.80 exactly. That
matters for a public repository: anyone can check my number.

**Speed.** The Apple M2 MPS backend ran 3 epochs in 18.8 s against 79.9 s on the CPU, about
4 times faster. One fold takes about 80-95 s and a LOSO run roughly 45 min, so the whole
experiment fits on a laptop.

### Augmentation, and an honest reading

Augmentation applies physical perturbations to the raw signals, before scaling:

- rotating each segment's axes by up to 10 degrees (the brace put on askew);
- gains of +/-5 % on the IMU and +/-30 % on the EMG (calibration, electrode contact);
- a global time warp of +/-15 % (a faster or slower patient).

The idea is to teach the network what must *not* change its answer. Measured with 5-fold
subject-wise splits:

| CNN | Macro-F1 | Alert AUROC |
|---|---|---|
| with augmentation | 0.654 | 0.844 |
| without augmentation | 0.642 | 0.838 |

A gain of **+0.01** macro-F1 and +0.006 AUROC, from one seed. I did not measure seed-to-seed
variation, so I read this as "probably neutral to slightly positive, not demonstrated". I
kept the augmentation because it is cheap and physically motivated, not because the number
proves it.

## 4. What the CNN does better than MiniRocket, and what it does not

| | MiniRocket | CNN | Ensemble |
|---|---|---|---|
| Macro-F1 | **0.700** | 0.668 | 0.683 |
| Squat / extension / gait F1 | 0.60 / 0.79 / 0.71 | 0.57 / 0.76 / 0.67 | 0.59 / 0.77 / 0.69 |
| Alert AUROC | 0.854 | 0.864 | **0.874** |
| Per-subject median balanced accuracy | 0.68 | **0.70** | 0.70 |

MiniRocket wins on macro-F1 in all three exercises. A plausible reason: with 2 764 examples
and 31 subjects, 10 000 fixed random kernels plus a ridge classifier are very hard to
overfit, while the CNN has to learn its 101 874 weights from the same few people. That is a
hypothesis; I have no experiment that isolates it.

The CNN is better at ranking (AUROC) and per-subject median, which matters because the alert
policy of chapter 4 works from a probability and a threshold, not from a class. The
ensemble, a plain mean of the two probability vectors, gives the best AUROC, because the two
models make partly different mistakes. A 0.03 gap on macro-F1 is small enough that I would
not rank the two on it.

## 5. Ablations: what does each sensor buy?

| MiniRocket (LOSO) | Macro-F1 | AUROC |
|---|---|---|
| Brace, IMU + EMG | 0.700 | 0.854 |
| Brace, IMU only | 0.700 | 0.852 |
| Same sensors on both legs | 0.700 | 0.869 |
| All 8 sensors | 0.719 | 0.885 |

| CNN (LOSO) | Macro-F1 | AUROC |
|---|---|---|
| Brace, IMU + EMG | 0.668 | 0.864 |
| Brace, IMU only | 0.696 | 0.861 |

![Ablations: sensors for MiniRocket (a), EMG for the CNN (b)](../../reports/figures/03_ablations.png)

Reading:

1. **The EMG brings nothing for these six errors.** Range of motion and posture are
   kinematic; the knee angle and the segment rotations already carry them. The CNN is even
   0.03 better *without* EMG, probably because two noisy channels add variance to a small
   dataset. EMG might matter for an error the dataset lacks, such as a quadriceps that does
   not fire; I cannot test that here.
2. **A single-leg brace loses little.** The other leg's sensors add 0.00 macro-F1 and 0.015
   AUROC. Even all 8 sensors only reach 0.719.
3. **Inter-subject variability is the bottleneck.** Adding more sensors does not break the
   ceiling around 0.70-0.72, so the limit is how different people are, not how much we
   measure per person. More subjects should help more than more sensors.

## 6. Where the CNN is wrong

Confusion matrix of the CNN under LOSO (rows are the true label, columns the prediction,
exercise known so each exercise is a 3x3 block). Order inside each block: correct, error A,
error B.

| Squat | correct | weight shift | leg forward |
|---|---|---|---|
| correct | 350 | 106 | 74 |
| weight shift | 109 | 126 | 44 |
| leg forward | 70 | 33 | 163 |

| Extension | correct | partial ROM | thigh lifted |
|---|---|---|---|
| correct | 207 | 36 | 51 |
| partial ROM | 26 | 245 | 14 |
| thigh lifted | 56 | 36 | 243 |

| Gait | correct | no full extension | hip abduction |
|---|---|---|---|
| correct | 143 | 25 | 10 |
| no full extension | 20 | 189 | 93 |
| hip abduction | 19 | 102 | 174 |

Two readings:

- **Weight shift is predicted "correct" 109 times out of 279 (39 %).** Shifting weight onto
  the healthy leg barely moves the injured knee, which chapter 1 predicted from the median
  angles (peaks of 97, 93 and 91 deg). Sensors on the injured leg alone are a weak witness
  for this error.
- **In gait, the two errors are confused with each other (93 and 102 windows), while correct
  gait is well separated** (143 of 178 correct; only 25 + 10 wrongly flagged as errors).
  "Something is wrong" is easier to detect than "what is wrong". This is why the product
  alerts on `p_error = 1 - p(correct)`, and why chapter 4 treats the choice of cue as a
  second, weaker decision.

## 7. Lessons

| Lesson | Evidence |
|---|---|
| A deep model must beat the cheap strong baseline to earn its place | CNN 0.668 vs MiniRocket 0.700 on macro-F1 |
| Compare on the metric the product uses | CNN wins on alert AUROC, 0.864 vs 0.854 |
| Ensembles of different model families help ranking | 0.874, the best AUROC |
| Padding leaks into outputs through the receptive field | a failed unit test; edge padding, same in training and deployment |
| A 0.01 gain from one seed is not a result | augmentation: 0.654 vs 0.642 |

## Check your understanding

1. Why can a unit test claiming "padded samples cannot change the output" fail even though
   the pooling is masked?
2. The CNN has lower macro-F1 than MiniRocket but higher AUROC. Why can both be true, and
   which would you quote for the alert product?
3. Dropping the EMG changes MiniRocket by 0.00 and the CNN by +0.03. Does this prove that
   muscle activity is useless for knee rehabilitation?
4. In gait, 93 and 102 windows of the two errors are confused with each other. Does this
   make the alert useless?

<details>
<summary>Answers</summary>

1. Masked pooling only ignores padded positions in the *last* feature map. The
   convolutions before it have a receptive field of about plus or minus 350 samples, so a
   valid position near the end of the repetition reads padded samples. Padding therefore
   affects the output, and must be realistic (edge padding) and identical in training and
   deployment.
2. Macro-F1 depends on the argmax of the three probabilities per exercise; AUROC depends on
   how well `p_error` ranks errors above correct repetitions at any threshold. A model can
   assign the wrong class slightly more often yet rank errors better. The alert fires on a
   threshold on `p_error`, so AUROC (and the operating point of chapter 4) is the relevant
   one.
3. No. It shows that for these six errors, which are about range of motion and posture, the
   IMUs already carry the information, with 31 subjects. An error such as a quadriceps that
   does not fire would be visible in the EMG and not necessarily in the kinematics, and this
   dataset has none.
4. No. The alert uses `p_error = 1 - p(correct)`. Of 302 "no full extension" windows, 189 + 93
   = 282 (93 %) are predicted as some error, and only 25 + 10 of 178 correct windows are.
   The confusion only weakens the choice of cue, not the decision to alert.

</details>

Next: [chapter 4, from probabilities to alerts](04-alerts.md).
