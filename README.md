# BLE Activity Recognition — ML workflow

Mini-project 3 of the BIP IoT course. A Blue Charm BC021 beacon broadcasts its acceleration over Bluetooth Low Energy; we sniff those packets with an Ubertooth One and train a small neural network that recognizes four activities:

**`static` · `walking` · `throwing` · `rotating`**

This repository covers the machine-learning part: from the dataset CSV to trained models, test results and (optionally) a live demo. How the data is captured and decoded is described in the Team Guide PDF in this folder.

> **Status:** the scripts follow `PLAN.md` (which also explains the reason behind every decision). They run on the two recordings in `data/`. `throwing` lost many packets (see `PLAN.md`, section 2). The first recording also contains `shaken` and `tapped`, two classes we removed; their rows are dropped when loading.

## The workflow in one picture

```
raw sniffer log ─► dataset (valid packets only) ─► trim transitions ─► split 30/20/20/30 ─► windows ─► augmentation ─► train 16 models ─► test ─► best model report ─► (optional) live demo
```

## The ideas you need, in plain words

You do not need an ML background to follow the project. These are the concepts used.

### Samples and windows

The beacon sends one reading (X, Y, Z) every 100 ms. One reading alone says almost nothing: a beacon being carried and a beacon lying still can show the same values at one instant. What distinguishes the activities is how the values **change over time**. So the model always receives a **window**: a short run of consecutive readings.

The window size (WS) is something we choose, and we try four options:

| WS | Duration | Trade-off |
|---|---|---|
| 5 samples | 0.5 s | Fast answer, little information |
| 15 samples | 1.5 s | Middle ground |
| 30 samples | 3.0 s | More information, slower to react |
| 60 samples | 6.0 s | Most information, slowest to react; fewer windows to learn from |

Settings like this one, chosen by us and not learned by the network, are called **hyperparameters**.

### Lost packets

The Ubertooth does not receive every packet: depending on the activity, 3 to 8 of every 10 are lost. The live demo will lose packets too, so the model has to cope with them.

We put the readings on a fixed timeline with one place every 100 ms. Where a packet is missing, we write a fixed **fill value** (the median X, Y, Z of the training data, stored in `data/fill_value.json`) and add a **4th number** to every reading: 1 if it really arrived, 0 if it was filled. So the network always knows which values are real. A window therefore always lasts exactly the time in the table above.

If no packet arrives for more than 3 s, that hole is not filled and no window crosses it.

*Watch out:* in our recordings some activities lost many more packets than others, so the network can partly recognize them by how many packets are missing. That works on these recordings but not live, where losses depend on where the beacon is. Recording all activities in the same conditions fixes it.

### Trimming the transitions

The activities are recorded one after another, and the beacon is moved by hand from one to the next. For a few seconds around every change, the label in the file does not match what the beacon is really doing. Teaching the network with wrongly labelled data would confuse it, so we throw away the **first and last 10 seconds of every activity**. The only exceptions are the very start and the very end of the whole recording, where nobody is moving the beacon between activities.

### Training, validation and test sets

The data of each activity is divided into four consecutive blocks, in time order: training 30 %, validation 20 %, test 20 %, training 30 %.

| Set | Share | Used for | Analogy |
|---|---|---|---|
| Training | 30 % at the start + 30 % at the end | The network learns from it | Exercises with solutions |
| Validation | 20 % | Deciding when to stop training and which model is best (seen in 8 random orientations, see below) | Mock exam |
| Test | 20 % | Final score, used once at the end | Real exam |

The test set must stay unseen until the end. If we made any decision by looking at it, the final score would no longer be honest.

Training sits at both ends because an activity changes while it is recorded (for example, the walking got faster towards the end). This way the network learns from the whole activity, and the validation set, in the middle, is a fair guide for choosing the best model.

The cut is done **per activity** (so each set has all four activities in the same proportion) and **before** creating the windows (otherwise overlapping, nearly identical windows would land in both training and test and the score would be inflated).

### Data augmentation

Imagine the beacon lying still on the desk: gravity shows up as about 1000 mg on the Z axis. Put it on its side and the same 1000 mg appears on X or Y; turn it upside down and it becomes −1000. All of these are `static`, but we cannot record every possible position.

Instead we **create them from the data we have**: we reorder the three axes (6 ways) and flip their signs (8 ways), giving 48 orientations of the same recording, and then turn it by a random 3D rotation, so tilted positions are covered too. The size of the acceleration is untouched, only its direction changes. This is called **data augmentation**.

- All classes get these orientation changes: in every activity the beacon can be held in any position. (Without the random rotation, a still beacon resting tilted was mistaken for `walking`, because walking was the only activity recorded tilted.)
- `static` and `rotating` can also be **played backwards** (last reading first): a still or rotated beacon looks the same in reverse. `walking` and `throwing` cannot: a step or a throw played backwards is not a real step or throw (for example, the sudden stop when the beacon is caught would come before it is thrown).
- Only real readings are turned; filled readings keep the fill value.
- It is applied to the training set, on the fly. The validation set is also checked in 8 fixed random orientations, so that the model chosen is not just the one that happens to suit the way the beacon was held while recording. The test set is used as recorded.

### The two types of model

| | MLP (multi-layer perceptron) | GRU (gated recurrent unit) |
|---|---|---|
| How it reads a window | All values at once, as one long list of WS × 4 numbers (X, Y, Z, real/filled) | One reading (4 numbers) after another, keeping a memory of what came before |
| Strength | Simple and very fast | Designed for sequences; understands order in time |
| Size options | 32 or 64 hidden nodes | 32 or 64 hidden nodes |

More nodes means more capacity to learn, but also more risk of memorizing the training data.

With 4 window sizes × 2 model types × 2 sizes we train **16 models** and compare them.

### Early stopping

Training repeats passes over the training set (**epochs**). At first the network improves on both training and validation data. After a while it keeps improving on the training data but gets worse on validation: it is memorizing instead of learning. This is **overfitting**.

Early stopping watches the validation error (on the rotated validation set) after every epoch. When it has not improved for 15 epochs in a row, training stops and the network returns to its best version.

### Metrics

| Metric | Question it answers |
|---|---|
| **Accuracy** | Out of all windows, how many were classified correctly? |
| **Precision** (per class) | When the model says "throwing", how often is it right? |
| **Recall** (per class) | Out of all real "throwing" windows, how many did it find? |
| **F1** (per class) | A single number combining precision and recall |
| **Macro F1** | The average F1 over the four classes. Our main number for comparing models on the test set. |
| **Confusion matrix** | A 4 × 4 table: rows are the real activity, columns are what the model answered. The diagonal holds the correct answers; everything off the diagonal shows which activity is mistaken for which. |

## Requirements

- Python 3.10 with these packages (the versions the project was developed with):

  | Package | Version |
  |---|---|
  | PyTorch (`torch`) | 2.6 |
  | NumPy | 1.26 |
  | pandas | 2.2 |
  | scikit-learn | 1.4 |
  | matplotlib | 3.10 |

- The recording in `data/`: the raw sniffer log `raw_all.txt.gz` (as written by `ubertooth-btle`, compressed) and `labels.csv` (activity, start, end in Unix seconds), written during the recording by `data/label.py`.

### From the raw log to the dataset

`python src/parse_raw.py` reads the raw log and `labels.csv` and writes `data/dataset_clean.csv` (columns `time, x, y, z, label`, plus RSSI, battery and temperature). It is already in the repository; run it again only after a new recording. Compared with the team's `data/parse.py` it does two more things:

- **Drops corrupted packets.** Radio packets are sometimes damaged in the air. Every BLE packet ends with a checksum (CRC); packets whose checksum is wrong are thrown away. In the first recording this removed 4.5 % of the packets, including impossible readings such as 32 767 mg.
- **Gives each packet a precise time.** `systime` in the log only counts whole seconds; the script adds up the `delta_t` of each packet (time since the previous one, in ms) to get times to the millisecond.

The first recording calls throwing `jumping`; `src/config.py` renames it when loading (`LABEL_ALIASES`). It also contains `tapped` and `shaken`, two classes we removed (taps are too short for our sampling rate; `shaken` lost most of its packets and was constantly confused with `walking`); those rows are dropped when loading (`DROP_LABELS`).

## How to run it

All commands are run from this folder.

```bash
# 0. Inspect the dataset: samples per label, segments, lost packets, trimming,
#    windows per set, plots in results/inspection/
python src/data.py

# 1. Train the 16 models (4 window sizes × MLP/GRU × 32/64 nodes)
python src/train.py

# 2. Test all of them and build the report for the best one
python src/evaluate.py
```

`--data <file>` selects another dataset CSV (default `data/dataset_clean.csv`). All settings (labels, trim length, window sizes, training settings) are in `src/config.py`. To train only some models, e.g. `python src/train.py --ws 15 --arch gru --hidden 64`. Training uses the GPU if there is one, otherwise the CPU.

### What you get

| File | Content |
|---|---|
| `results/inspection/` | Step 0: plots of the recording (trimmed parts and the three sets shaded), one plot per activity, segment and count tables |
| `results/training_log.csv` | One row per model: stopping epoch, best validation loss and macro F1, training time |
| `results/summary.csv` | One row per model: validation score, accuracy, macro F1, per-class F1 (validation and test), per-class precision and recall, number of parameters, inference time. An empty F1 cell means the class has no windows in that set |
| `results/comparison.png` | Bar chart comparing the 16 models |
| `results/models/` | The trained weights of each model, with its training curves |
| `results/best/confusion_matrix.png` | Confusion matrix of the best model (counts and percentages) |
| `results/best/architecture.png` | Scheme of the best model (layers, sizes, parameters), ready for slides |
| `results/best/training_curves.png` | Training and validation loss per epoch, with the stopping point |
| `results/best/classification_report.txt` | Precision, recall and F1 per class, confusion matrix and the rotation test |
| `results/best/misclassified.png` | Examples of windows the model got wrong |
| `results/best/robustness.csv` | Accuracy of the best model on the test set turned into the 48 axis orientations and 48 random rotations |

The best model is the one with the highest **validation score**: the average over the four classes of log(F1 + 0.2), using each class's F1 on the **validation** set in its 8 random orientations. The logarithm makes a class with F1 near 0 cost much more than a nearly perfect class gains, so the winner is the model that recognizes all four activities best, not the one that is perfect on a few. A class with no validation windows (for example `throwing` with a long window) counts as F1 = 0. Ties go to the smaller model. Its test results are then reported.

### How to read the results

- Look at the confusion matrix first. A strong diagonal means the model works. A large number off the diagonal tells you which two activities are being confused.
- `throwing` (thrown in the air and caught, a little over half a second per throw) is expected to do badly with WS = 5: a 0.5 s window does not even hold one complete throw.
- An accuracy of almost 100 % is a warning sign, not a success. Check that the three sets are really separate.
- When two models score about the same, prefer the smaller and faster one. Validation scores a few hundredths apart are a tie: compare the per-class F1 in `results/summary.csv`.

## Optional: real-time inference

A laptop with the Ubertooth can show the detected activity live. It uses its own, much smaller Python environment.

### How it works

1. `ubertooth-btle` sniffs BLE advertising packets and writes them to a pipe.
2. `tshark` (the command-line version of Wireshark, installed with it) reads the pipe and keeps only the packets from our beacon, using the MAC address in `MAC_address.txt`.
3. The Python script decodes X, Y, Z from each packet and keeps the most recent WS readings on the same 100 ms timeline as in training: missing packets get the fill value and are marked as filled, and after more than 3 s without packets it starts again.
4. The model classifies those readings and prints the result.

The script does **not** classify at every packet. It classifies once, and when it has finished, it takes the newest readings and classifies again. On a slow laptop this simply means fewer predictions per second; packets never pile up.

### One-time setup

In the training environment, export the best model:

```bash
python src/export_weights.py   # creates realtime/model.npz and checks it against PyTorch
```

On the laptop (copy the `realtime/` folder and `MAC_address.txt` to it):

```bash
sudo apt install ubertooth wireshark tshark
python3 -m venv rt-env
source rt-env/bin/activate
pip install -r realtime/requirements.txt     # NumPy only
```

The only Python package needed is NumPy. The network is small, so its calculations are written directly as matrix operations and PyTorch is not required on the laptop.

The byte positions of X, Y and Z (Step 4 of the Team Guide) are set at the top of `realtime/realtime_inference.py`. Packets with a wrong checksum are ignored.

### Running

```bash
# Terminal 1: capture
mkfifo /tmp/pipe
ubertooth-btle -n -q /tmp/pipe

# Terminal 2: inference
source rt-env/bin/activate
python realtime/realtime_inference.py --pipe /tmp/pipe --mac-file MAC_address.txt
```

Without the Ubertooth, you can test the script by replaying a recorded CSV (here 5× faster than real time); the recorded label is printed next to each prediction:

```bash
python realtime/realtime_inference.py --replay data/dataset_clean.csv --speed 5
```

Example output (`filled` = how many of the readings in the window were missing packets):

```
12:03:41  walking  (91 %)  filled 25/60
12:03:42  walking  (93 %)  filled 24/60
12:03:44  static   (97 %)  filled 12/60
```

## Repository layout

```
PLAN.md                 work plan and the reasons for each decision
README.md               this file
MAC_address.txt         MAC address of our beacon
data/                   raw recording, labels, team scripts, and dataset_clean.csv
src/                    training and evaluation scripts
realtime/               live inference script and its requirements
results/                generated tables, figures and models
```

## Troubleshooting

| Problem | Likely cause | What to do |
|---|---|---|
| Label not recognized | Label spelled differently in the CSV | Check the label names in `src/config.py` |
| Accuracy near 100 % | Windows shared between sets | Check the split is done before windowing |
| A class has 0 windows in a set | Holes of more than 3 s in that part of the recording | Check `results/inspection/`; record again closer to the Ubertooth |
| Live: many readings `filled` | Poor reception | Move the Ubertooth closer to the beacon; the model was trained on recordings with fewer losses for most activities |
| Validation score much higher than test | Validation and test contain different situations (e.g. different beacon faces) | Look at which windows fail in `results/best/misclassified.png` |
| Live script prints nothing | Wrong MAC, or beacon not advertising | Check the filter in Wireshark first (Step 3 of the Team Guide) |
| Live values look wrong (no ~1000 mg when still) | Wrong byte positions or byte order | Redo the gravity test from Step 4 of the Team Guide |
