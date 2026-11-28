# Chapter 2: Measuring honestly

> Learning journal, chapter 2. Chapter 1 built the inputs. Here I build the **ruler**: how to
> split data, which metrics to report, and which reference models give the numbers meaning.
> Code: [`splits.py`](../../src/knee_rehab_alerts/splits.py),
> [`evaluate.py`](../../src/knee_rehab_alerts/evaluate.py),
> [`models/baselines.py`](../../src/knee_rehab_alerts/models/baselines.py),
> [`models/tabular.py`](../../src/knee_rehab_alerts/models/tabular.py).

**Takeaway in one line.** The same model scores 0.930 or 0.700 depending only on how the data
are split. A good evaluation is more valuable than a good model, because it is the only thing
that tells you whether the model works on a new patient.

## 1. The lie a random split tells

The usual recipe is: shuffle the examples, train on 80%, test on 20%. It works when examples
are independent. Here they are not. Repetitions of one person are **near-duplicates**: same
body, same sensor placement, same habits. With a random split, repetitions of the same
patient land in both train and test, and the model can score well by **recognising the
person** instead of the **error**. The score then says nothing about a new patient, which is
what a rehabilitation app meets every day.

I measured the effect with the **same model** (MiniRocket, section 6), changing only the
split:

| Split | Macro-F1 | Gait macro-F1 |
|---|---|---|
| Random (examples shuffled) | 0.930 | 1.00 |
| Leave-one-subject-out | 0.700 | 0.71 |

The gap is **23 points**. Gait reaches a perfect 1.00 under the random split because a walk
is cut into overlapping 6 s windows (chapter 1): a window in the test set has a neighbour
shifted by 1 s in the training set, nearly the same signal with the same label. The model
is not classifying gait, it is looking up a neighbour.

Random splitting is kept in [`splits.py`](../../src/knee_rehab_alerts/splits.py) only to
demonstrate this, and its docstring says never to use it to report.

## 2. Leave-one-subject-out (LOSO)

The rule: **a subject is never on both sides of a split**. LOSO is the strictest version:

- 31 folds, one per subject; each subject is tested exactly once, by a model that never saw
  them;
- predictions of all folds are concatenated ("out-of-fold") and the metrics are computed on
  that.

There is a second, quieter trap: tuning on the test set. Early stopping, probability
temperature and alert thresholds all need data to be chosen on. So inside each fold, **4
training subjects are held out as validation**:

| Set | Subjects per fold | Used for |
|---|---|---|
| Test | 1 | final predictions, touched once |
| Validation | 4 | early stopping, temperature, thresholds |
| Train | 26 | fitting the model |

The rule is enforced by code, not by good intentions:

- `assert_disjoint_subjects` raises if a subject appears in two sets, and every fold calls it
  when built;
- [`tests/test_splits.py`](../../tests/test_splits.py) asserts that LOSO never shares a
  subject, that every subject is tested once, and (the interesting one)
  `test_random_split_leaks_and_the_check_catches_it`: a test proving that a random split
  *does* leak, so that the guard itself is known to work.

Two more leakage sources are closed:

| Source | How it is closed |
|---|---|
| Statistics for scaling (channel mean/std) | fitted on the training subjects only (`ChannelScaler` in [`baselines.py`](../../src/knee_rehab_alerts/models/baselines.py)), refit in each fold |
| Handcrafted features | each is computed from one example only, with no statistic across examples, so they are leak-free by construction ([`features.py`](../../src/knee_rehab_alerts/features.py)) |

The per-subject EMG scale of chapter 1 is also safe: it never uses labels.

## 3. Metrics: choosing what to count

### The known-exercise mask

In real use, the app knows which exercise it is guiding. So a model trained on 9 labels
only has to answer "correct, error A or error B?". At prediction time I keep the 3
probabilities of the current exercise and renormalise
([`mask_to_exercise`](../../src/knee_rehab_alerts/evaluate.py)). Use what you already know
instead of asking the model to rediscover it.

### Macro-F1, not accuracy

F1 combines precision and recall of one class. **Macro-F1** averages F1 over classes, so
each class weighs the same. Accuracy would be dominated by the largest class: there are 530
correct squats against 178 correct gait windows. A model that never flags a rare error
would lose almost nothing in accuracy but a lot in macro-F1.

I also report macro-F1 per exercise.

### Alert metrics

What the patient experiences is an alert: `p_error = 1 - p(correct)`, and an alert fires
above a threshold. This gives sensitivity (errors caught), specificity (correct repetitions
left alone) and precision (alerts that were justified), plus the threshold-free AUROC (the
probability that an error is scored higher than a correct repetition).

### AUROC computed per exercise

A subtle point. A pooled AUROC over all exercises rewarded a model that
knows nothing: the constant **class-prior** model scored **0.61 pooled** just because gait
windows are more often errors than squats, so "gait implies higher error score" ranks
things correctly without looking at any signal. The fix is to compute AUROC **within each
exercise**, then average
([`summarize`](../../src/knee_rehab_alerts/evaluate.py)).

There is a second effect, visible only under LOSO. The class-prior model scores **0.43** per
exercise (below the 0.5 of chance). Removing a subject who makes many errors lowers the
error rate in the training set, so the constant prediction moves the wrong way on exactly
that subject. A "below chance" baseline is not a bug, it is leave-one-out bias made visible.

### Pooled vs per subject

Pooled metrics concatenate all folds, which is stable even when a subject lacks classes. But
a mean hides who is badly served. The per-subject balanced accuracy shows the spread:
**the minimum is around 0.2-0.3 for every model**, so some patients are poorly served
whatever the model. That belongs in any honest report.

## 4. Reference models, and why they matter

A score means nothing without references. Four baselines of increasing strength, all
evaluated under LOSO on the brace view (IMU + EMG):

| Model | What it is | Idea |
|---|---|---|
| B0 | class prior | predict training class frequencies: the floor |
| B1 | readable rules | one depth-2 decision tree per exercise on 4 features |
| B2 | handcrafted features + boosting | 35 features, gradient-boosted trees |
| B3 | MiniRocket + ridge | random convolution kernels, linear classifier |

**B1** uses `knee_min`, `knee_range`, `thigh_gx_range` and `quad_max`. A depth-2 tree is a
set of if/then rules a physiotherapist can read and argue with. Thresholds are learnt on
training subjects rather than tuned by eye, because thresholds tuned while looking at
results quietly overfit.

**B2** extracts 35 interpretable numbers per example (range of motion, timing, smoothness,
muscle peaks) and feeds them to gradient boosting. Hyper-parameters are fixed and
conservative: with 31 subjects, tuning them would overfit the tuning.

## 5. Results under LOSO

| Model | Macro-F1 | Squat | Extension | Gait | Alert AUROC |
|---|---|---|---|---|---|
| B0 class prior | 0.216 | - | - | - | 0.43 |
| B1 readable rules | 0.491 | 0.43 | 0.58 | 0.47 | 0.70 |
| B2 features + boosting | 0.631 | 0.52 | 0.75 | 0.62 | 0.82 |
| B3 MiniRocket | 0.700 | 0.60 | 0.79 | 0.71 | 0.85 |

Reading the table:

- **B0 at 0.216 is the floor.** Any model near it learnt nothing, or has a bug.
- Each step up (rules, then features, then random kernels) adds 14 and 7 points of macro-F1
  after B1, which itself is 27 points above the floor: the full signal beats short summaries.
- **Squat errors are the hardest, extension errors the easiest**, at every level of model
  strength. This was predictable from chapter 1: weight shift and leg-forward barely change
  the injured knee's angle (peaks 97/93/91 deg), while partial range of motion shows up as
  a 33 vs 4 deg gap.

A deep network is justified only if it beats B3. Those results come in chapter 3.

## 6. What MiniRocket does

MiniRocket (Dempster et al., 2021) slides about 10 000 fixed, short kernels (small
patterns of weights) over each channel of a time series, at several dilations (stretches).
For each kernel it keeps one number: the proportion of positive values (PPV) of the
convolution output, compared with a bias drawn from training examples. Nothing in the
convolutions is learnt; only a ridge classifier (a linear model with L2 penalty) is trained
on the 10 000 resulting features. That makes it fast, hard to overfit, and the standard
strong reference in time-series classification. The biases come from training data, so it
is refit in each fold.

See [`MiniRocketRidge`](../../src/knee_rehab_alerts/models/baselines.py).

## 7. Lessons

| Lesson | Evidence in this project |
|---|---|
| The split decides the score | 0.930 (random) vs 0.700 (LOSO), same model |
| Windows of one recording are not independent | gait 1.00 vs 0.71 |
| Guard rules with tests | `tests/test_splits.py`, including a test that a random split leaks |
| Pick metrics against the dumbest model | pooled AUROC gave a model with no signal 0.61 |
| A mean hides the worst-served users | per-subject minimum 0.2-0.3 |
| Always report a floor and a strong cheap reference | B0 0.216, B3 0.700 |

## Check your understanding

1. Why does the gait macro-F1 reach 1.00 under a random split but 0.71 under LOSO?
2. Why are 4 extra subjects held out as validation inside each LOSO fold, when the test
   subject is already held out?
3. A pooled AUROC gives the constant class-prior model 0.61. Where does that number come
   from, and how does the per-exercise AUROC fix it?
4. The class-prior model has a per-exercise AUROC of 0.43 under LOSO. Is something broken?

<details>
<summary>Answers</summary>

1. Gait trials are long walks cut into overlapping 6 s windows with a 1 s hop. Under a
   random split, neighbouring windows of the same walk land on both sides, so the model
   recognises a near-copy of a training window. Under LOSO the whole subject is unseen, so
   only genuine generalisation counts.
2. Early stopping, temperature scaling and alert thresholds are chosen on some data. If that
   were the test subject, the test score would be tuned and optimistic. The validation
   subjects (distinct from train and test) absorb all the tuning, so the test subject is
   touched once, at the end.
3. Gait windows are more often errors than squats in the data, so a constant model that
   always outputs "errors are likely" ranks gait above squat and scores above chance purely
   from the class mix. Computing AUROC within each exercise removes that cross-exercise
   effect: the constant model then has nothing to rank.
4. Nothing is broken. Leaving out a subject who makes many errors lowers the training error
   rate, so the constant prediction moves in the wrong direction for precisely that
   subject. Below-chance scores for a constant model are an artefact of leave-one-out, and
   a reminder that this baseline is a floor, not a competitor.

</details>

Next: chapter 3, the neural networks (not written yet).
