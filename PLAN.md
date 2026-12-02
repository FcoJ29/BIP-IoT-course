# PLAN — BLE Activity Recognition (ML part)

This is the work plan for the machine-learning part of Mini-project 3 (Steps 7–8 of the Team Guide PDF).
It says **what** we will build, **in which order**, and **why** each decision was taken.
`README.md` explains how to run it and the ML concepts behind it.

## 1. Goal

A BLE beacon broadcasts its acceleration (X, Y, Z, in mg) about every 100 ms.
From a short sequence of those readings, a small neural network must say which of five things is happening:

| Class | Meaning |
|---|---|
| `static` | The beacon is still, resting on any of its faces |
| `shaken` | The beacon is shaken continuously in the hand |
| `tapped` | The beacon itself is tapped repeatedly while lying flat on the table |
| `walking` | Someone walks while carrying the beacon |
| `jumping` | Someone jumps while carrying the beacon |

> These classes replace the ones in the Team Guide (*flat, tilted, shaken, tapped*).

Deliverables: a table comparing 12 trained models on the test set, a detailed analysis of the best one (including its confusion matrix), and — optionally — a script that recognizes the activity live.

## 2. Starting point and assumptions

| Item | Status |
|---|---|
| Dataset | One CSV file, to be copied into this folder. Expected columns: `time, x, y, z, label` (plus `session` if available). |
| Sampling period | 100 ms (10 samples per second) |
| Recording | The beacon is moved **by hand** from one activity to the next, so the seconds around each change of label are not clean data (see Step 1). |
| Software | Python 3.10 with PyTorch 2.6, NumPy 1.26, pandas 2.2, scikit-learn 1.4 and matplotlib 3.10. Nothing else is needed for training. |
| Beacon MAC address | Stored in `MAC_address.txt` |

**To confirm when the CSV arrives** (Step 0 below): the exact column names, the exact spelling of the five labels, the order in which the activities were recorded, and whether there is a `session` column.

## 3. Pipeline overview

```
dataset.csv
    │
    ▼
[0] Inspect ──► [1] Trim transitions, split 60/20/20 per label ──► [2] Cut into windows (WS = 5, 15, 30)
                                                        │
                                                        ▼
                                  [3] Augment (training set only; static, shaken, tapped)
                                                        │
                                                        ▼
                         [4] Train 12 models (MLP/GRU × 32/64 × 3 WS), early stopping
                                                        │
                                                        ▼
                         [5] Test all 12 ──► [6] Detailed report of the best one
                                                        │
                                                        ▼
                                  [7] (optional) Real-time inference on a laptop
```

## 4. Steps

### Step 0 — Inspect the dataset

- Load the CSV, print the number of samples per label and per session.
- Plot X/Y/Z over time for each label. `static` must look like three flat lines; `shaken` must oscillate.
- List the recording as a sequence of **segments** (a segment = an uninterrupted run of one label), with the start time, end time and duration of each.
- Check the time between consecutive samples. The Ubertooth sometimes misses packets, so some gaps will be longer than 100 ms. We record how often that happens.

**Done when:** we know the column names, the label names, and the data looks like the activities.

### Step 1 — Trim the transitions, then split 60 / 20 / 20 by label

**1a. Trim.** Between two activities someone picks the beacon up and puts it in its new position. During those seconds the label says one thing and the beacon does another. So, for every segment, we discard:

- its **first 10 seconds** (100 samples), and
- its **last 10 seconds**,

with two exceptions: the beginning of the very first segment of the recording and the end of the very last one are kept, because no hand-over happens there.

```
recording:  |── static ──|── shaken ──|── tapped ──|── walking ──|── jumping ──|
discarded:             ▓▓ ▓▓        ▓▓ ▓▓        ▓▓ ▓▓         ▓▓ ▓▓
                       (10 s on each side of every change of label)
```

The cut uses the timestamps, not a fixed number of rows, so lost packets do not shorten it. The number of samples removed per label is printed.

**1b. Split.** For **each label separately**, the remaining samples are kept in time order and cut into three consecutive blocks:

```
static:   |──────── train 60% ────────|── val 20% ──|── test 20% ──|
shaken:   |──────── train 60% ────────|── val 20% ──|── test 20% ──|
tapped:   ...
walking:  ...
jumping:  ...
```

If a label was recorded in several segments, the same cut is made inside each segment.

Two rules:

1. **Split first, cut windows afterwards.** Windows overlap each other. If we shuffled windows randomly, almost identical windows would end up in both training and test, and the test accuracy would be falsely high.
2. **No window crosses a block boundary or a trimmed gap.**

*Known limitation:* training and test data still come from the same recording sessions, so the result is somewhat more optimistic than testing on a completely new session (which is what the Team Guide suggests). This goes in the report's limitations section.

### Step 2 — Cut into windows

A model does not classify one sample; it classifies a **window** of `WS` consecutive samples.

| WS | Duration | Input shape |
|---|---|---|
| 5 | 0.5 s | 5 × 3 |
| 15 | 1.5 s | 15 × 3 |
| 30 | 3.0 s | 30 × 3 |

- Windows slide one sample at a time (stride 1), to get as many training examples as possible.
- Values are divided by 1000 (mg → g) so they are around ±1, which neural networks handle better. The same constant is used for all three axes, which keeps the augmentation of Step 3 valid.
- Windows that contain a large time gap (missing packets for more than 0.3 s) are discarded.

### Step 3 — Data augmentation (training set only)

**Idea:** if the beacon rests on a different face, the physical situation is the same (`static`) but gravity appears on a different axis, or with the opposite sign. We can create those cases artificially without recording them:

- **Permuting axes:** reorder (X, Y, Z), e.g. → (Z, X, Y). 6 possible orders.
- **Inverting axes:** multiply one or more axes by −1. 8 possible sign combinations.

The values themselves are never changed, only where they sit and their sign. Which variants are allowed depends on the class:

| Class | Axis permutations | Sign inversions | Variants | Reason |
|---|---|---|---|---|
| `static` | all 6 | all 8 | 48 | The beacon can rest on any face. |
| `shaken` | all 6 | all 8 | 48 | It can be held in any orientation while shaken. |
| `tapped` | only X ↔ Y (**Z stays in place**) | all 8 | 16 | The beacon must lie flat on the table to be tapped, so gravity is always on Z. Moving Z to another position would create a situation that cannot happen. Turning it around on the table (X ↔ Y, signs) is still realistic. |
| `walking`, `jumping` | none | none | 1 | Not augmented. |

Other decisions:

| Decision | Why |
|---|---|
| Applied only to the **training** set | Validation and test must contain only real, recorded data. |
| Applied **randomly, on the fly**: every time a window of an augmented class is shown to the network, it gets one of its allowed variants at random | Storing all the copies would make `static` and `shaken` 48× bigger than `walking` and `jumping`, and the network would be biased towards them. On-the-fly keeps the five classes balanced while the network still sees every orientation over the epochs. |

*Risk to watch:* `walking` and `jumping` are not augmented, so the network sees them only in the orientations we recorded. It could learn a shortcut such as "gravity on this axis ⇒ walking". We check this in Step 6 by also evaluating the best model on a rotated copy of the test set.

### Step 4 — Train the 12 models

Every combination of:

| Hyperparameter | Values |
|---|---|
| Window size (WS) | 5, 15, 30 |
| Architecture | MLP, GRU |
| Hidden nodes | 32, 64 |

→ 3 × 2 × 2 = **12 models**.

- **MLP:** the window is flattened into one vector of WS × 3 numbers → hidden layer (32 or 64 nodes, ReLU) → output layer with 5 nodes (one per class). It sees all samples at once and has no built-in notion of time order.
- **GRU:** a recurrent layer (32 or 64 nodes) reads the window sample by sample, keeping a memory → its final state goes to an output layer with 5 nodes. It is built for sequences.

Training settings (identical for all 12, so the comparison is fair):

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Maximum epochs | 200 |
| **Early stopping** | After each epoch, measure the loss on the validation set. If it has not improved for 15 epochs, stop and go back to the weights of the best epoch. |
| Random seed | Fixed (42), so results can be reproduced |

For each model we save: its weights, its training curves (training and validation loss per epoch), and the epoch at which it stopped.

### Step 5 — Test all models

Each model is evaluated **once** on the test set, which it has never seen. Reported in one table (`results/summary.csv`) and one bar chart:

| Metric | What it tells us |
|---|---|
| Accuracy | Fraction of windows classified correctly |
| Macro F1 | Average of the per-class F1 scores; penalizes a model that is good on some classes and bad on others |
| Per-class precision and recall | Which classes are the problem |
| Number of parameters | Model size |
| Inference time per window | Whether it is fast enough for real time |

**The "best model" is chosen by its macro F1 on the validation set, not on the test set.** If we picked the winner by looking at test results, the test set would no longer be an unbiased exam.

### Step 6 — Detailed report of the best model

- **Confusion matrix** (counts and row-normalized percentages).
- Per-class precision / recall / F1 table.
- Training curves, with the early-stopping epoch marked.
- A few misclassified windows plotted (X/Y/Z), to understand *why* it fails.
- Robustness check: accuracy on the test set after applying the 48 orientation variants (see the risk in Step 3).
- 2–3 sentences of interpretation. We expect `tapped` to be the hardest class: a tap lasts tens of milliseconds and we only sample every 100 ms, so many taps fall between two packets and the window can look like `static`. `walking` and `jumping` are both rhythmic body movements and may also be confused with each other.

### Step 7 — (Optional) Real-time inference

Goal: a laptop with the Ubertooth shows live which activity is happening.

```
ubertooth-btle ──► pipe ──► tshark (filter by MAC) ──► Python: decode X,Y,Z ──► buffer of last WS samples
                                                                                        │
                                                    print the predicted class ◄── model ┘
```

- **Capture:** `tshark` is the command-line engine of Wireshark and is installed together with it. It reads the Ubertooth pipe, keeps only the packets whose advertising address equals the MAC in `MAC_address.txt`, and prints the sensor bytes line by line. Python decodes X, Y, Z with the byte map from Step 4 of the Team Guide.
- **Minimal environment:** a new Python virtual environment containing **only NumPy**. The trained network is small enough that its maths can be written directly in NumPy (a few matrix multiplications), so PyTorch — several hundred MB — is not needed on the laptop. A script exports the weights of the best model to a file, and verifies that the NumPy version gives the same outputs as PyTorch on the test set.
- **Inference loop, designed for a slow laptop:** a background thread only stores incoming samples in a buffer holding the last `WS`. The main loop takes the newest `WS` samples, runs the model, prints the result, and only then takes the newest samples again. It does **not** try to classify at every new packet; if inference is slower than the packet rate, the samples in between are simply skipped, and no backlog builds up.
- Output: one line per prediction with the time, the class and the confidence.

## 5. Files to be created

```
dataset.csv                  (provided by the team)
src/
  config.py                  all settings in one place (WS values, sizes, paths, seed)
  data.py                    load CSV, trim transitions, split 60/20/20, build windows
                             (run on its own, it does the Step 0 inspection)
  augment.py                 axis permutations and sign inversions
  models.py                  MLP and GRU definitions
  train.py                   trains the 12 models with early stopping
  evaluate.py                test metrics, summary table, best-model figures
  export_weights.py          saves the best model for the real-time script
realtime/
  requirements.txt           numpy only
  realtime_inference.py      live capture + inference
results/                     created by the scripts: models, tables, figures
```

## 6. Checklist

- [ ] Dataset CSV copied into this folder
- [ ] Step 0 — data inspected, column and label names confirmed
- [ ] Step 1–3 — trimming, split, windows and augmentation implemented and checked (class counts per set printed)
- [ ] Step 4 — 12 models trained
- [ ] Step 5 — summary table and comparison chart
- [ ] Step 6 — best-model figures, including the confusion matrix
- [ ] Step 7 — (optional) real-time demo working
- [ ] Results copied into the report (Step 8 of the Team Guide)

## 7. Risks

| Risk | What we do about it |
|---|---|
| `tapped` cannot be told apart (taps fall between samples) | Visible in the confusion matrix; larger WS should help. If it stays bad, discuss it in the report as a sampling-rate limitation. |
| Accuracy close to 100 % | Suspicious. Re-check that no window crosses the train/val/test boundaries. |
| Model depends on orientation for `walking` / `jumping` | Rotated-test check in Step 6. |
| Lost packets make the real sampling period irregular | Gaps measured in Step 0; windows with large gaps discarded. |
| 10 s is not enough to remove a slow hand-over | Check the Step 0 plots around each change of label; the trim length is one setting in `config.py`. |
| Few windows for WS = 30 | Stride 1 maximizes the number of windows; early stopping limits overfitting. |
