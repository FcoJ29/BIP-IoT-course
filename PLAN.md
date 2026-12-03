# PLAN — BLE Activity Recognition (ML part)

This is the work plan for the machine-learning part of Mini-project 3 (Steps 7–8 of the Team Guide PDF).
It says **what** we will build, **in which order**, and **why** each decision was taken.
`README.md` explains how to run it and the ML concepts behind it.

## 1. Goal

A BLE beacon broadcasts its acceleration (X, Y, Z, in mg) about every 100 ms.
From a short sequence of those readings, a small neural network must say which of four things is happening:

| Class | Meaning |
|---|---|
| `static` | The beacon is still, resting on any of its faces |
| `walking` | Someone walks while carrying the beacon |
| `throwing` | The beacon is thrown in the air and caught again, at a steady rhythm (each throw lasts a little over half a second) |
| `rotating` | The beacon is rotated in the hand |

> These classes replace the ones in the Team Guide (*flat, tilted, shaken, tapped*). `tapped` was part of our first plan but was removed after the first recording: at our sampling rate most taps are not captured, so a tapped beacon looks like a still one (see section 2). `shaken` was removed at the end: it lost most of its packets and was constantly confused with `walking` (section 2).

Deliverables: a table comparing 16 trained models on the test set, a detailed analysis of the best one (including its confusion matrix), and — optionally — a script that recognizes the activity live.

## 2. Starting point and assumptions

| Item | Status |
|---|---|
| Dataset | First recording in `data/` (not final: `walking` is missing). `src/parse_raw.py` turns the raw sniffer log + `labels.csv` into `data/dataset_clean.csv` with columns `time, x, y, z, label`, keeping only packets with a valid checksum (CRC). One recording, no `session` column; about 10 minutes per activity, with pauses between activities. `throwing` is recorded as `jumping` and renamed when loading. |
| Sampling period | 100 ms (10 samples per second) sent by the beacon, but many packets are lost, and how many depends on the activity: about 6 of every 10 arrive for `static`, 3 for `shaken`, 4–5 for `tapped`, fewer than 2 for `throwing`. |
| Recording | The beacon is moved **by hand** from one activity to the next, so the seconds around each change of label are not clean data (see Step 1). |
| Software | Python 3.10 with PyTorch 2.6, NumPy 1.26, pandas 2.2, scikit-learn 1.4 and matplotlib 3.10. Nothing else is needed for training. |
| Beacon MAC address | Stored in `MAC_address.txt` |

**Findings on the first recording:**

- With a 0.3 s gap rule, packet loss leaves almost no windows for `shaken` and `throwing` at WS ≥ 15. **Decision:** the limit is now 1.0 s (Step 2). Even so, `throwing` only has windows at WS = 5 and 15; the real fix is to record `shaken` and `throwing` again with the beacon closer to the Ubertooth.
- `static` was recorded on several faces, one after another, so training, validation and test contain different faces. Validation happened to contain no flat `static` windows, so its scores were misleadingly high.
- `static` lying flat was classified as `tapped`, even in the training data: with so few samples per second, most taps are not captured and a tapped window looks like a still, flat beacon. **Decision:** `tapped` is removed and replaced by `rotating`. Its rows in the first recording are dropped when loading (`DROP_LABELS` in `src/config.py`).
- `walking` and `rotating` came with the second recording.

**Findings on the second recording and the first full training** (all 16 models):

- The second recording (`walking`, `rotating`, recorded as `rolling`) loses far fewer packets: a gap over 0.3 s in 10–21 % of steps, against 26 % for `shaken` and 50 % for `throwing` in the first one.
- With only the 48 axis swaps/flips, `static` resting tilted was always called `walking`. **Decision:** random 3D rotations added (Step 3). `static` recall on the test set went from about 50 % to 95–100 %. `rotating` is recognized almost perfectly (recall 0.88–1.00).
- `walking` is the weakest class (recall 0.2–0.7), mostly mistaken for `shaken`. The walking got more intense towards the end of the recording (the variation of the acceleration grows from about 0.12 g in the training part to 0.21 g in the test part), so the test windows look more like shaking.
- Validation and test scores often disagree (validation macro F1 0.53–0.83, test 0.52–0.72), because the three sets cover different minutes of each activity and the activities change over time. More recordings (several sessions per activity) would make the choice of the best model more reliable.
- Choosing the best model by validation macro F1 picked an MLP with WS = 60 (test accuracy 0.93, macro F1 0.71) that looked good only because it was scored on easy classes: at WS = 60 there are no `throwing` windows at all and only 2 test `shaken` windows, and its test F1 was about 0 for both. **Decision:** the best model is now chosen with a score that rewards balance across all 5 classes and counts a missing class as a failure (Step 5).
- With that rule the best model is the MLP with 32 nodes and WS = 5 (677 parameters): test accuracy 0.77, macro F1 0.67, F1 per class `static` 0.94, `shaken` 0.27, `walking` 0.60, `throwing` 0.64, `rotating` 0.88. It is the only kind of model that recognizes all five activities. `shaken` stays the hardest class with any rule, because test `walking` windows look like shaking. These were the results before lost packets were filled in (next findings).

**Findings when filling in lost packets** (all 16 models retrained):

- Even with the 1.0 s limit, `throwing` had no windows at WS = 30 and 60, and validation and test at WS = 30 would have needed a limit of about 1.3 s, WS = 60 about 2.1 s. Raising the limit alone would stretch a "6 s" `throwing` window over 30–40 s of real time. **Decision:** samples now sit on a fixed 100 ms grid; a lost packet is filled with a fixed value and a 4th input marks it as filled; holes up to 3.0 s are filled (Step 2). Every window size now has 600–1,200 `throwing` windows in validation and in test.
- The share of filled samples depends on how each activity was recorded: about 84 % for `throwing` and 76 % for `shaken`, against 35–42 % for the others. A model that sees **only** the real/filled input (no X, Y, Z) already reaches a test F1 of 0.62–0.68 for `throwing`. Part of what the networks learn about `throwing` and `shaken` is therefore the reception quality, not the movement. Recording all activities in the same conditions (close to the Ubertooth) removes this.
- A minimum share of real samples per window would limit that effect, but with the current recording it leaves almost no `throwing` windows at WS = 60: 87 in validation and 16 in test with at least 30 % real samples, none with 50 %.
- Choosing by validation in the recorded orientation favoured a model that happened to suit that orientation: its test accuracy was 0.81 as recorded but 0.71 on average over random orientations. Validation and test come from consecutive minutes of the same recording, with the beacon held the same way, so both rewarded the same luck. **Decision:** the validation set is seen in 8 fixed random orientations, both for early stopping and for choosing the best model (Steps 4 and 5).
- With both changes the best model is the GRU with 64 nodes and WS = 60: test accuracy 0.66, macro F1 0.66, F1 per class `static` 0.90, `shaken` 0.30, `walking` 0.13, `throwing` 0.95, `rotating` 1.00; mean accuracy 0.70 on rotated copies of the test set. The four WS = 60 models score within 0.03 of each other on validation, which is a tie. On test, the MLP with 64 nodes is clearly more balanced (F1 0.82 / 0.53 / 0.53 / 0.87 / 1.00).
- `shaken` and `walking` are the weak pair: validation does not predict their test results (for the chosen model, `walking` F1 is 0.73 on validation and 0.13 on test), because both activities change over the recording and test is the last part. A second recording session of each activity, or validation and test taken from several places in the recording, would make the choice more reliable.

**Final decision: `shaken` removed** (all 16 models retrained with 4 classes):

- `shaken` lost about 76 % of its packets and was confused with `walking` in both directions by every model. It is removed; its rows are dropped when loading (`DROP_LABELS`). The fill value is recomputed without it (19, 281, 171.5 mg).
- Best model: GRU with 32 nodes and WS = 60 (3,780 parameters; validation score 0.175, tied with the 64-node GRU, so the smaller one wins). Test accuracy 0.97, macro F1 0.97; F1 per class `static` 0.96, `walking` 0.94, `throwing` 0.98, `rotating` 1.00. Its only errors: 68 `static` and 33 `throwing` windows called `walking`. On rotated copies of the test set its accuracy stays at 0.97 on average (lowest 0.93).
- Longer windows and GRUs win clearly: test macro F1 0.61–0.76 at WS = 5, up to 0.93 at WS = 15, 0.94 at WS = 30 and 0.97 at WS = 60. GRUs beat MLPs of the same window size by 0.05–0.15.
- The packet-loss shortcut for `throwing` (section above) is still possible, since its windows are still mostly filled.

**Final decision: split 30 / 20 / 20 / 30** (all 16 models retrained):

- With 60 / 20 / 20, test was always the last part of each activity, and the network never trained on it; `walking` got faster and stronger towards the end, so validation could not predict test. **Decision:** every activity is now cut into training 30 %, validation 20 %, test 20 %, training 30 % (Step 1). The network learns from the beginning and the end of each activity.
- Validation now predicts test much better: their macro F1 differ by 0.02 on average, against 0.05 before. Mean test macro F1 over the 16 models rose from 0.83 to 0.90; every model improved or stayed equal, the MLPs most.
- Best model: GRU with 64 nodes and WS = 15 (13,700 parameters; validation score 0.155, practically tied with the 64-node GRU at WS = 30, 0.153). Test accuracy 0.95, macro F1 0.95; F1 per class `static` 0.96, `walking` 0.92, `throwing` 0.96, `rotating` 0.97. On rotated copies of the test set its accuracy stays at 0.96 on average. The WS = 60 models reach 0.97–0.99 on test but score slightly lower on validation.
- The two test sets are not the same exam: the new one sits between two training blocks, which is easier than testing on the last minutes. The old 60 / 20 / 20 results (best test macro F1 0.97, mean 0.83) are the more pessimistic estimate for a completely new recording.

## 3. Pipeline overview

```
raw log + labels.csv ──► parse_raw.py (valid packets only) ──► dataset_clean.csv
    │
    ▼
[0] Inspect ──► [1] Trim transitions, split 30/20/20/30 per label ──► [2] 100 ms grid, fill lost packets, cut into windows (WS = 5, 15, 30, 60)
                                                        │
                                                        ▼
                                  [3] Augment (training set; 48 orientations + random rotation, time reversal where valid)
                                                        │
                                                        ▼
                         [4] Train 16 models (MLP/GRU × 32/64 × 4 WS), early stopping on rotated validation
                                                        │
                                                        ▼
                         [5] Test all 16 ──► [6] Detailed report of the best one
                                                        │
                                                        ▼
                                  [7] (optional) Real-time inference on a laptop
```

## 4. Steps

### Step 0 — Inspect the dataset

- Load the CSV, print the number of samples per label and per session.
- Plot X/Y/Z over time for each label. `static` must look like three flat lines; `rotating` must swing slowly between the axes.
- List the recording as a sequence of **segments** (a segment = an uninterrupted run of one label), with the start time, end time and duration of each.
- Check the time between consecutive samples. The Ubertooth sometimes misses packets, so some gaps will be longer than 100 ms. We record how often that happens.

**Done when:** we know the column names, the label names, and the data looks like the activities.

### Step 1 — Trim the transitions, then split 30 / 20 / 20 / 30 by label

**1a. Trim.** Between two activities someone picks the beacon up and puts it in its new position. During those seconds the label says one thing and the beacon does another. So, for every segment, we discard:

- its **first 10 seconds** (100 samples), and
- its **last 10 seconds**,

with two exceptions: the beginning of the very first segment of the recording and the end of the very last one are kept, because no hand-over happens there.

```
recording:  |── static ──|── walking ──|── throwing ──|─ rotating ─|
discarded:             ▓▓ ▓▓         ▓▓ ▓▓          ▓▓ ▓▓
                       (10 s on each side of every change of label)
```

The cut uses the timestamps, not a fixed number of rows, so lost packets do not shorten it. The number of samples removed per label is printed.

**1b. Split.** For **each label separately**, the remaining samples are kept in time order and cut into four consecutive blocks, with training at both ends:

```
static:   |── train 30% ──|── val 20% ──|── test 20% ──|── train 30% ──|
walking:  ...
throwing: ...
rotating: ...
```

If a label was recorded in several segments, the same cut is made inside each segment. The blocks are set by `SPLIT_PLAN` in `src/config.py`.

*Why training at both ends:* an activity changes while it is recorded (the walking got faster and stronger towards the end). With training only at the start, validation and test held situations the network had never seen, and validation was a poor guide for choosing the best model (section 2). With training at both ends, the network sees the whole range, and validation and test sit in the middle.

Two rules:

1. **Split first, cut windows afterwards.** Windows overlap each other. If we shuffled windows randomly, almost identical windows would end up in both training and test, and the test accuracy would be falsely high.
2. **No window crosses a block boundary or a trimmed gap.** The two training blocks of an activity are kept apart, so no window joins them across the validation and test minutes.

*Known limitation:* training and test data still come from the same recording sessions, and test is now surrounded by training data, so windows at its edges are only seconds away from training windows. Dropping a few seconds at each boundary would make the score more conservative. The result is therefore somewhat more optimistic than testing on a completely new session (which is what the Team Guide suggests). This goes in the report's limitations section.

### Step 2 — Cut into windows

A model does not classify one sample; it classifies a **window** of `WS` consecutive samples, one every 100 ms.

| WS | Duration | Input shape |
|---|---|---|
| 5 | 0.5 s | 5 × 4 |
| 15 | 1.5 s | 15 × 4 |
| 30 | 3.0 s | 30 × 4 |
| 60 | 6.0 s | 60 × 4 |

**Lost packets are filled in, and marked as filled.** The packets are placed on a fixed grid of one sample every 100 ms: each packet goes `round(time since the previous packet / 0.1 s)` places after the previous one, so every lost packet leaves one empty place. Packet times fall on clean multiples of about 0.1 s, so this is unambiguous.

- **Fill value:** an empty place gets one fixed value, the median X, Y, Z of the training packets (18.5, 141, 270.5 mg). It is computed once and stored in `data/fill_value.json`, and recomputed only when the dataset changes. It is not a real reading, and it does not need to be: the 4th input tells the network that it is not real.
- **4th input:** next to X, Y, Z every sample carries a 1 (real packet) or a 0 (filled). The network can learn to ignore filled samples, or to use how many packets were lost.
- **Why fill instead of skipping:** without filling, a window of WS received packets lasts longer the more packets are lost (a WS = 15 window lasted about 2 s for `static` but 4.2 s for `throwing`), and at WS = 30 and 60 `throwing` had no windows at all. With the grid, every window covers exactly WS × 0.1 s, and the live demo, which will lose packets too, sees windows built the same way.
- **Why not interpolate:** for `throwing` most values would be invented curves that look real. A fixed value plus a "filled" mark is honest about what is missing.

- Windows slide one sample at a time (stride 1), to get as many training examples as possible.
- Values are divided by 1000 (mg → g) so they are around ±1, which neural networks handle better. The same constant is used for all three axes, which keeps the augmentation of Step 3 valid.
- Holes longer than **3.0 s** are not filled: no window touches them. Such holes are pauses or lost reception rather than normal packet loss. Every window also contains at least one real packet.

### Step 3 — Data augmentation (training set only)

**Idea:** if the beacon rests on a different face, the physical situation is the same (`static`) but gravity appears on a different axis, or with the opposite sign. We can create those cases artificially without recording them:

- **Permuting axes:** reorder (X, Y, Z), e.g. → (Z, X, Y). 6 possible orders.
- **Inverting axes:** multiply one or more axes by −1. 8 possible sign combinations.
- **Random 3D rotation:** turn the window by a random angle around a random axis. The 48 swaps and sign flips only give positions with gravity along one axis; the random rotation also covers tilted positions, like a beacon leaning against something or held at an angle.
- **Reversing time:** play the window backwards (last sample first). A still or rotated beacon played backwards is still still or rotated.

The size of the acceleration is never changed, only its direction and the order of the samples. Only real samples are turned; filled samples keep the fill value, exactly as in the live demo. All classes receive the orientation changes (one of the 48 swaps/flips, then a random rotation), because none of the activities depends on how the beacon is oriented. Time reversal is only used where the activity looks the same backwards:

| Class | Orientation (48 swaps/flips + random rotation) | Time reversal | Reason |
|---|---|---|---|
| `static` | yes | yes | The beacon can rest in any position; a still beacon looks the same backwards. |
| `walking` | yes | **no** | The beacon can be carried in any orientation. But each step has a sharp impact (heel strike) followed by a smoother phase; backwards, the impact would come at the end, which does not happen. |
| `throwing` | yes | **no** | The beacon can be held, thrown and caught in any orientation. But a throw is not symmetric in time (push up, free fall, sudden stop when caught); backwards it is not a real throw. |
| `rotating` | yes | yes | Rotation can start from any orientation and turn around any axis; backwards it is a rotation in the other direction. |

Other decisions:

| Decision | Why |
|---|---|
| Applied to the **training** set | The network learns from every orientation. |
| The validation set is also seen in **8 fixed random orientations** (no time reversal) | Early stopping and the choice of the best model would otherwise favour models that happen to suit the orientation the beacon had while recording. The orientations are fixed (seed), so every epoch and every model is judged on the same set. The test set is used as recorded. |
| Applied **randomly, on the fly**: every time a window is shown to the network, it gets a new random orientation (and, where allowed, a random time direction) | Random rotations have infinitely many possibilities, so they cannot be stored. On-the-fly uses no extra memory, and the network sees a different version of each window in every epoch. |

*Why the random rotation was added:* with only the 48 swaps/flips, a `static` beacon resting tilted (gravity shared between X and Y) was always classified as `walking`. All training `static` windows had gravity along one axis, while `walking` is always carried tilted, so the network had learned the shortcut "tilted ⇒ walking".

*Risk to watch:* if augmentation is not effective, the network may still depend on the orientations we recorded. We check this in Step 6 by also evaluating the best model on rotated copies of the test set.

### Step 4 — Train the 16 models

Every combination of:

| Hyperparameter | Values |
|---|---|
| Window size (WS) | 5, 15, 30, 60 |
| Architecture | MLP, GRU |
| Hidden nodes | 32, 64 |

→ 4 × 2 × 2 = **16 models**.

- **MLP:** the window is flattened into one vector of WS × 4 numbers → hidden layer (32 or 64 nodes, ReLU) → output layer with one node per class (4). It sees all samples at once and has no built-in notion of time order.
- **GRU:** a recurrent layer (32 or 64 nodes) reads the window sample by sample (4 numbers each), keeping a memory → its final state goes to an output layer with one node per class. It is built for sequences.

Training settings (identical for all 16, so the comparison is fair):

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Maximum epochs | 200 |
| **Early stopping** | After each epoch, measure the loss on the validation set (in its 8 random orientations). If it has not improved for 15 epochs, stop and go back to the weights of the best epoch. |
| Random seed | Fixed (42), so results can be reproduced |

For each model we save: its weights, its training curves (training and validation loss per epoch), and the epoch at which it stopped.

### Step 5 — Test all models

Each model is evaluated **once** on the test set, which it has never seen. Reported in one table (`results/summary.csv`) and one bar chart:

| Metric | What it tells us |
|---|---|
| Accuracy | Fraction of windows classified correctly |
| Macro F1 | Average of the per-class F1 scores; penalizes a model that is good on some classes and bad on others |
| Per-class F1, on validation and on test | How well each activity is recognized; the validation values are the ones used to choose the best model |
| Validation score | The number used to choose the best model (see below) |
| Per-class precision and recall | Which classes are the problem |
| Number of parameters | Model size |
| Inference time per window | Whether it is fast enough for real time |

**The "best model" is chosen by its score on the validation set, not on the test set.** If we picked the winner by looking at test results, the test set would no longer be an unbiased exam.

**The score that chooses the best model** is the average over the 4 classes of log(F1 + 0.2), with each class's F1 measured on the validation set in its 8 random orientations (Step 3). Ties go to the model with fewer parameters.

- **Why a logarithm:** it rewards balance. Raising one class from F1 = 0.9 to 1.0 adds little, but a class near F1 = 0 costs a lot. A model that recognizes all four activities reasonably beats one that is perfect on two and useless on two, even if their macro F1 is the same.
- **Why + 0.2:** log(0) is minus infinity, so without the offset a single class with F1 = 0 would rule a model out completely. With it, F1 = 0 costs log(0.2) ≈ −1.6.
- **A class with no validation windows counts as F1 = 0**, i.e. log(0.2). Otherwise a window size too long for a class (e.g. `throwing` at WS = 60 before lost packets were filled) would get an easier exam with fewer classes. A model that cannot be checked on an activity cannot be trusted with it live.

The rule is set in `src/config.py` (`SELECTION_OFFSET`, `VAL_ROTATIONS`) and applied in `src/evaluate.py`.

*Caution:* when several models are within a few hundredths of each other, the difference is noise; look at their per-class F1 before trusting the order.

### Step 6 — Detailed report of the best model

- **Confusion matrix** (counts and row-normalized percentages).
- Per-class precision / recall / F1 table.
- Training curves, with the early-stopping epoch marked.
- A few misclassified windows plotted (X/Y/Z), to understand *why* it fails.
- A scheme of the network (`architecture.png`), drawn from the trained model, for slides.
- Robustness check: accuracy on the test set turned into the 48 axis orientations and into 48 random 3D rotations (see the risk in Step 3). Since training uses random orientations, the accuracy should barely change.
- 2–3 sentences of interpretation. We expect `throwing` to do badly with WS = 5: one throw-and-catch lasts a little over half a second (5–6 samples), so a 0.5 s window does not even contain one full throw and can look like a short jolt of `walking`. From WS = 15 on, every window holds two or more throws and the rhythm becomes visible.

### Step 7 — (Optional) Real-time inference

Goal: a laptop with the Ubertooth shows live which activity is happening.

```
ubertooth-btle ──► pipe ──► tshark (filter by MAC) ──► Python: decode X,Y,Z + time ──► 100 ms grid, last WS samples
                                                                                        │
                                                    print the predicted class ◄── model ┘
```

- **Capture:** `tshark` is the command-line engine of Wireshark and is installed together with it. It reads the Ubertooth pipe, keeps only the packets whose advertising address equals the MAC in `MAC_address.txt`, and prints the sensor bytes line by line. Python decodes X, Y, Z with the byte map from Step 4 of the Team Guide.
- **Minimal environment:** a new Python virtual environment containing **only NumPy**. The trained network is small enough that its maths can be written directly in NumPy (a few matrix multiplications), so PyTorch — several hundred MB — is not needed on the laptop. A script exports the weights of the best model to a file, and verifies that the NumPy version gives the same outputs as PyTorch on the test set.
- **Lost packets, as in training:** the buffer uses the same 100 ms grid. Each lost packet becomes a filled sample with the fill value stored in the exported model file, marked 0 in the 4th input. After a hole longer than 3.0 s the buffer starts again from empty. The windows it builds are identical to the training windows (checked by replaying the recording).
- **Inference loop, designed for a slow laptop:** a background thread only stores incoming samples in a buffer holding the last `WS`. The main loop takes the newest `WS` samples, runs the model, prints the result, and only then takes the newest samples again. It does **not** try to classify at every new packet; if inference is slower than the packet rate, the samples in between are simply skipped, and no backlog builds up.
- Output: one line per prediction with the time, the class, the confidence and how many samples of the window were filled.

## 5. Files to be created

```
data/                        raw recording (compressed), labels.csv, the team's scripts,
                             dataset_clean.csv and fill_value.json (value of a lost packet)
src/
  parse_raw.py               raw log -> dataset_clean.csv (CRC check, precise time)
  config.py                  all settings in one place (WS values, sizes, paths, seed)
  data.py                    load CSV, trim transitions, split 30/20/20/30, 100 ms grid with
                             filled lost packets, build windows
                             (run on its own, it does the Step 0 inspection)
  augment.py                 orientations, random rotations, time reversal; rotated validation
  models.py                  MLP and GRU definitions
  train.py                   trains the 16 models with early stopping
  evaluate.py                test metrics, summary table, best-model figures
  architecture.py            scheme of the best model for slides (called by evaluate.py)
  export_weights.py          saves the best model for the real-time script
realtime/
  requirements.txt           numpy only
  realtime_inference.py      live capture + inference
results/                     created by the scripts: models, tables, figures
```

## 6. Checklist

- [x] First recording in `data/` (walking missing)
- [ ] Final recording, including `walking` and `rotating`
- [x] Step 0 — data inspected, column and label names confirmed (first recording)
- [ ] Step 1–3 — trimming, split, windows and augmentation implemented and checked (class counts per set printed)
- [ ] Step 4 — 16 models trained
- [ ] Step 5 — summary table and comparison chart
- [ ] Step 6 — best-model figures, including the confusion matrix
- [ ] Step 7 — (optional) real-time demo working
- [ ] Results copied into the report (Step 8 of the Team Guide)

## 7. Risks

| Risk | What we do about it |
|---|---|
| Accuracy close to 100 % | Suspicious. Re-check that no window crosses the train/val/test boundaries. |
| Model depends on the beacon's orientation | All classes augmented with the 48 orientations plus random 3D rotations; rotated-test check in Step 6. |
| Lost packets make the real sampling period irregular | Fixed 100 ms grid; lost packets filled with a fixed value and marked as filled; holes over 3.0 s not filled. |
| The network recognizes an activity by its **packet loss** instead of its movement (in our recordings `throwing` loses far more packets than the rest, and the 4th input shows the network exactly which ones) | Confirmed: the real/filled input alone gives `throwing` an F1 of about 0.65 (section 2). The live demo also loses packets, but how many depends on where the beacon is, not on the activity. Record all activities in the same conditions, close to the Ubertooth, so that losses are similar for all of them. |
| 10 s is not enough to remove a slow hand-over | Check the Step 0 plots around each change of label; the trim length is one setting in `config.py`. |
| Few windows for WS = 60 (6 s) | Lost packets are filled, so only holes over 3.0 s and the segment ends limit the windows; stride 1 maximizes them. The Step 0 window counts show whether every set has enough. |
| Validation does not predict test for activities that change during the recording (e.g. `walking`) | Record several sessions per activity; treat close validation scores as a tie. |
