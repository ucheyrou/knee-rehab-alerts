# Chapter 1: Knowing the data before modelling

> Learning journal, chapter 1 of the project. The goal here is not a model yet. It is to
> understand exactly what the numbers in the files mean, and to turn them into model inputs
> without silently breaking anything. Companion notebook:
> [`notebooks/01-data-exploration.ipynb`](../../notebooks/01-data-exploration.ipynb).

**Takeaway in one line.** Most of the work in an applied ML project is making sure the
inputs mean what you think they mean. A wrong sign, a wrong axis or a non-causal filter does
not crash anything; it produces a model that looks fine and is wrong.

## 1. The problem and the dataset

The project reads the signals of an instrumented knee brace (an inertial sensor on the
thigh, one on the shank, and two muscle sensors) and flags how a rehabilitation exercise
was executed. No public dataset comes from the target brace, so the first decision is to
find the closest real data.

I chose **KneE-PAD** (Kasnesis et al., *Scientific Data*, 2025; Zenodo
`10.5281/zenodo.12112951`, CC BY 4.0). Why it fits:

| Property | Value |
|---|---|
| Subjects | 31 real patients with knee pathologies (meniscus, osteoarthritis, tendonitis, 3 ligament cases: subjects 11, 16, 19), ages 18-68 |
| Sensors | 8 Delsys sensors: rectus femoris, hamstrings, tibialis anterior, gastrocnemius, on each leg |
| Rates | EMG 1259.26 Hz, 6-axis IMU (accelerometer + gyroscope) 148.15 Hz |
| Labels | 9 = 3 exercises x (correct + 2 typical errors) |
| Trials | 2 086 usable (2 trials with an empty IMU file were dropped) |

Real patients matter: healthy volunteers who imitate errors move differently from people
with a damaged knee. File integrity was checked with md5 sums after download.

| Exercise | Correct | Error A | Error B |
|---|---|---|---|
| Squat | correct | weight shift onto the healthy leg | injured leg placed forward |
| Seated knee extension | correct | partial range of motion | thigh lifted off the chair |
| Gait | correct | no full extension | hip abduction (straight leg swung out) |

The reader is in [`data/kneepad.py`](../../src/knee_rehab_alerts/data/kneepad.py).

## 2. Reading the file layout correctly

Each trial has an `imu.npy` of shape `(48, T)`. What are the 48 rows? 8 sensors x 6
channels, **sensor-major**: sensor `k` occupies rows `6k` to `6k+5`, accelerometer first
(`ax, ay, az, gx, gy, gz`). I did not take this on faith; two checks on the data:

- the norm of the accelerometer triplet has a median of 0.97-1.06 g for every sensor. Gravity
  is 1 g, so those three rows really are an accelerometer;
- the gyroscope rows have a standard deviation of tens of deg/s, as a moving limb should.

The same reading was cross-checked against the dataset authors' own notebooks.

## 3. The canonical frame: signs are where bugs hide

A sensor reports vectors in **its own axes**. To compare datasets, legs and sensors I
define one convention (documented at the top of
[`signal.py`](../../src/knee_rehab_alerts/signal.py)):

- **X** along the segment, pointing toward the foot;
- **Z** out of the skin;
- **Y** medial, which is the knee flexion axis.

KneE-PAD's axes differ, so the mapping is `X = KP_y`, `Y = -KP_x`, `Z = KP_z`. Left legs are
**mirrored** so the model sees one kind of leg: `ay`, `gx` and `gz` flip sign. The gyroscope
flips differently from the accelerometer because angular velocity is a **pseudo-vector**: the
component normal to the mirror plane (`gy`) keeps its sign, the other two flip.

"Verified" means measured, not assumed. Three independent checks:

| Check | Result |
|---|---|
| Seated, the thigh is horizontal: `az` should read about +1 g | +0.88 / +0.92 g |
| Both legs squat with the same global orientation: their `gx` should correlate | 0.97 |
| d(inclination)/dt computed from the accelerometer vs the gyroscope | correlation 0.83-0.91 |

**Lesson: check signs on the data. A sign error does not crash; it silently mirrors a
movement.** If I had guessed one sign wrong, the knee angle would have come out as an
extension instead of a flexion, and every later number would have been quietly meaningless.

## 4. From two IMUs to a knee angle

The knee angle is not measured; it is computed. Each segment's sagittal inclination is
`atan2(az, -ax)` from gravity alone (exact when still, noisy when moving). Integrating the
gyroscope gives a smooth angle that drifts. A **complementary filter**
([`signal.py`](../../src/knee_rehab_alerts/signal.py), `inclination`) trusts the gyroscope
on short time scales and gravity on long ones, with a 0.5 s time constant. The knee angle
is then `inclination(thigh) - inclination(shank)`: 0 deg for a straight leg, positive when
flexed.

### Sanity table

Once the pipeline ran, I checked that the medians of the knee angle look like what a
physiotherapist expects:

| Exercise / label | Result (median knee angle, deg) |
|---|---|
| Squat | starts about 0, peaks about 97 |
| Correct extension | goes from 86 to 4 (full extension) |
| Partial-ROM extension | bottoms out at 33 |
| Thigh-lift extension | bottom at 16 |
| Correct gait | min -5, max 55 |
| Gait, no full extension | min +3 |
| Gait, hip abduction | max 40 |

Left and right legs give the same results, which shows the mirroring works.

![Median knee angle with interquartile band, by exercise and class](../../reports/figures/01_knee_angle_by_class.png)

Two honest caveats are visible here. A negative minimum (-5 deg) is physically impossible:
the sensors sit on muscle bellies, so absolute angles are offset by a few degrees.
**Thresholds on absolute angles are therefore fragile**; the differences between classes
(33 vs 4 deg) are what is robust.

## 5. Resampling and the EMG envelope

The target brace samples the IMU at 100 Hz and the raw EMG at 1000 Hz, so I resample
KneE-PAD to those rates ([`resample`](../../src/knee_rehab_alerts/signal.py)). Polyphase
filtering is exact and fast when the ratio is a small fraction: 148.148 -> 100 Hz is
exactly 27/40. The same call applies an anti-aliasing filter.

Raw EMG is an oscillation around zero; its **envelope** (how strongly the muscle fires) is
the useful quantity:

1. 20 Hz high-pass (removes movement artefacts);
2. moving RMS over 100 ms;
3. downsample to 100 Hz.

**Every step is causal**: it only uses past samples, because a phone can only use what has
already happened. The tempting alternative is `filtfilt`, a zero-phase filter that looks
both ways in time and gives a nicer-looking envelope. Training on `filtfilt` envelopes and
deploying causal ones is a **silent train/serve mismatch**: the model never saw the signal
it receives in production, and no test fails.

## 6. Per-subject EMG normalisation, without labels

EMG amplitude depends on skin, fat and electrode placement, so raw values cannot be
compared across people. Each subject's envelope is divided by that subject's own **95th
percentile** per channel
([`normalise_emg_per_subject`](../../src/knee_rehab_alerts/data/build.py)).

The brace would use a reference contraction at the start of a session; KneE-PAD has none.
My statistic is **label-free**: it never looks at which class a repetition belongs to. That
matters because a statistic computed per subject and per class would feed the answer into
the input, a form of leakage (chapter 2). A label-free scale only needs the subject's
signals, which are available at deployment too.

## 7. From trials to examples

The model input is a fixed 6 s window (600 samples at 100 Hz). Trials are of two kinds:

| Exercise | What a trial is | Duration | What I do |
|---|---|---|---|
| Squat, extension | a single repetition | 2.5-8 s (95% under 5 s) | one example, edge-padded or centre-cropped to 6 s |
| Gait | a whole walk, 97 trials | 7-31 s | 6 s windows, 1 s hop |

**Edge padding, not zero padding.** Padding by repeating the last sample means "the patient
holds the final position". Zeros would look like a sudden loss of gravity on the
accelerometers, a fake event the model could learn
([`fit_length`](../../src/knee_rehab_alerts/data/build.py)).

The result is **2 764 examples**. Per label (in the order of the table in section 1):

| | Correct | Error A | Error B | Total |
|---|---|---|---|---|
| Squat | 530 | 279 | 266 | 1 075 |
| Extension | 294 | 285 | 335 | 914 |
| Gait (windows) | 178 | 302 | 295 | 775 |

Gait counts are windows, not independent repetitions: overlapping windows of one walk are
near-duplicates. This will matter a lot in chapter 2.

![Class counts](../../reports/figures/01_class_counts.png)

Not every patient did every class (subjects 12 and 25 only did squats):

![Which subject did which class](../../reports/figures/01_subject_class_matrix.png)

### Three sensor views

[`data/build.py`](../../src/knee_rehab_alerts/data/build.py) builds the same examples for
three sets of sensors, to answer "what would a different brace give?".

| View | IMU channels | EMG channels | Meaning |
|---|---|---|---|
| `brace` | 12 | 2 | injured leg only: the target brace (headline) |
| `brace_bilateral` | 24 | 4 | same sensors on both legs |
| `full` | 48 | 8 | all 8 sensors, an upper bound |

## 8. Second dataset: PHYTMO, fetched cheaply

KneE-PAD is the main dataset. As an external check I also use PHYTMO (García-de-Villa et
al., *Scientific Data*, 2022; Zenodo `10.5281/zenodo.6319979`): 30 healthy volunteers,
thigh and shank IMUs at 100 Hz, squats and seated knee flexion-extension, correct and wrong
series.

The archive is 3.7 GB, but I needed only 1 352 CSV files (137 MB compressed). The trick is
**HTTP range requests**: `remotezip` reads the zip's central directory (the index at the
end of the file) and downloads only the members requested
([`download_subset`](../../src/knee_rehab_alerts/data/phytmo.py)). Not downloading 3.5 GB
that you do not need is a legitimate engineering skill.

Same discipline as before: the frame mapping was verified on the data (standing `ax` is
-0.99/-1.01 g; derivative correlations 0.79-0.91). Four recordings were dropped for NaNs in
40% of their rows. PHYTMO has no repetition boundaries, so repetitions are cut later with
knee-angle peaks (11-12 repetitions per series). Reader:
[`data/phytmo.py`](../../src/knee_rehab_alerts/data/phytmo.py).

## 9. What the plots already tell us

Before any model, the figures say where to expect difficulty.

- **Gait extremes.** Because a 6 s window starts at a random point of the stride, the
  median curve is flat. Summarising each window by its minimum and maximum angle separates
  the classes much better:

![Gait: knee angle range per window](../../reports/figures/01_gait_angle_range.png)

- **Squat errors are subtle in the knee angle.** Peak median flexion is 97 / 93 / 91 deg for
  correct / weight shift / injured leg forward. Only "injured leg forward" shows a
  difference, rising about 10-15% later. A model that sees only this knee's angle will find
  squat errors hard. This prediction is confirmed in chapter 2.
- **EMG is informative but noisy.** Peak quadriceps in extension is 0.69 (partial ROM) vs
  1.14 (correct); hamstrings in gait are 0.41 (hip abduction) vs 0.50-0.54. The bands
  overlap far more than in the knee angle.

![EMG envelope by class](../../reports/figures/01_emg_by_class.png)

A single example, as the model receives it:

![One correct squat: angle, gyroscopes, EMG](../../reports/figures/01_example.png)

## 10. What I would do differently / lessons

| Lesson | Why it matters |
|---|---|
| Verify axes and signs on the data | Errors are silent and mirror the movement |
| Keep every preprocessing step causal | Otherwise training data differs from what is deployed |
| Normalise without labels | Label-dependent statistics leak the answer |
| Pad with edges, not zeros | Padding must not invent physical events |
| Look at the data per class first | It predicts which errors will be hard to detect |
| Windows from one walk are not independent | Sets up the splitting rule of chapter 2 |

## Check your understanding

1. The IMU array has 48 rows. How would you convince yourself that rows `0-2` are an
   accelerometer, without reading the documentation?
2. Why does mirroring a left leg flip `ay`, `gx` and `gz` but keep `gy`?
3. A colleague proposes `filtfilt` for the EMG envelope because the curves look cleaner.
   What goes wrong in deployment, and why will no test catch it?
4. Why is the per-subject EMG scale computed from percentiles of the signal rather than, say,
   from the mean of each class?

<details>
<summary>Answers</summary>

1. Compute the norm of each triplet while the limb is still or slow: if it is close to 1 g
   (here, median 0.97-1.06 g per sensor), it is an accelerometer measuring gravity. The
   other triplet has a standard deviation of tens of deg/s, as angular rate should.
2. A mirror reflection flips the coordinate normal to the mirror plane (medio-lateral
   acceleration `ay`). Angular velocity is a pseudo-vector (cross-product like), so the
   component along the mirror normal (`gy`, the flexion axis) is unchanged and the two
   components in the plane (`gx`, `gz`) flip.
3. `filtfilt` uses future samples, which a phone does not have in real time. The model is
   trained on a signal that is never available at deployment, so its inputs shift
   silently. Every test on offline data still passes, because the offline data are
   zero-phase too.
4. A percentile of the subject's whole recording is label-free: it can be computed at
   deployment and cannot leak the class into the input. A per-class mean would require
   knowing the label, which is exactly what the model is supposed to predict.

</details>

Next: [chapter 2, measuring honestly](02-evaluation.md).
