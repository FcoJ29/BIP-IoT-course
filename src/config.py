"""All settings of the ML pipeline in one place.

Change values here, not inside the other scripts. Every choice is explained in PLAN.md.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset_clean.csv"   # made by src/parse_raw.py
# Value written in place of a lost packet (median X, Y, Z of the training packets, in mg).
# Computed once by src/data.py and stored here; recomputed when the dataset changes.
FILL_PATH = ROOT / "data" / "fill_value.json"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
BEST_DIR = RESULTS_DIR / "best"
INSPECT_DIR = RESULTS_DIR / "inspection"
REALTIME_DIR = ROOT / "realtime"
EXPORT_PATH = REALTIME_DIR / "model.npz"

# ----------------------------------------------------------------------------
# Dataset (Step 0)
# ----------------------------------------------------------------------------
# Column names in the CSV. SESSION_COL is optional: if the column is missing,
# the whole file is treated as a single recording.
TIME_COL = "time"
AXIS_COLS = ["x", "y", "z"]
LABEL_COL = "label"
SESSION_COL = "session"

# The four classes. Labels in the CSV are compared in lower case without spaces,
# so "Static " also matches "static". The order fixes the class numbers 0..3.
LABELS = ["static", "walking", "throwing", "rotating"]

# Labels recorded under another name: the first recording calls throwing 'jumping',
# the second calls rotating 'rolling'.
LABEL_ALIASES = {"jumping": "throwing", "rolling": "rotating"}

# Labels that exist in older recordings but are no longer used; their rows are dropped.
# 'tapped' was removed: at our sampling rate most taps are not captured, so it looked like 'static'.
# 'shaken' was removed: it lost most of its packets and was constantly confused with 'walking'.
DROP_LABELS = ["tapped", "shaken"]

SAMPLE_PERIOD_S = 0.1  # the beacon advertises every 100 ms

# ----------------------------------------------------------------------------
# Trimming and split (Step 1)
# ----------------------------------------------------------------------------
TRIM_S = 10.0                  # seconds removed on each side of every change of label
# What is left of every segment is cut, in time order, into these consecutive blocks.
# Training at both ends puts validation and test in the middle of each activity, so the
# network also learns from the end of each recording (where e.g. walking got faster).
SPLIT_PLAN = [("train", 0.3), ("val", 0.2), ("test", 0.2), ("train", 0.3)]
SPLITS = ("train", "val", "test")

# ----------------------------------------------------------------------------
# Windows (Step 2)
# ----------------------------------------------------------------------------
WINDOW_SIZES = [5, 15, 30, 60]
STRIDE = 1
SCALE_MG = 1000.0    # values are divided by this: mg -> g
# Fixed time grid: one sample every SAMPLE_PERIOD_S. A lost packet becomes a "filled" sample
# with the stored median value (FILL_PATH), and a 4th input says whether each sample is
# real (1) or filled (0). A hole longer than MAX_GAP_S is not filled: no window crosses it.
MAX_GAP_S = 3.0
N_INPUTS = 4         # X, Y, Z, real (1) / filled (0)

# ----------------------------------------------------------------------------
# Augmentation (Step 3) — what each class is allowed to receive
# Orientation:
#   "all"    : 6 axis orders x 8 sign combinations = 48 variants
#   "none"   : no orientation change
# ----------------------------------------------------------------------------
AUGMENT = {
    "static": "all",
    "walking": "all",
    "throwing": "all",
    "rotating": "all",
}
# After the axis variant, turn the window by a random 3D rotation (any angle), so that
# tilted positions are covered too (classes with rule "all" only).
RANDOM_ROTATION = True
# The validation set is also seen in random orientations, so that early stopping and the
# choice of the best model do not favour models that happen to suit the orientation the
# beacon had while recording: VAL_ROTATIONS copies of every validation window, each in a
# fixed random orientation (axis variant + 3D rotation, as in training; no time reversal).
VAL_ROTATIONS = 8
VAL_ROTATION_SEED = 123
# Time reversal: the window is played backwards (last sample first). Only for
# activities that look physically the same backwards; walking and throwing do not.
REVERSIBLE = ["static", "rotating"]

# ----------------------------------------------------------------------------
# Models and training (Step 4)
# ----------------------------------------------------------------------------
ARCHITECTURES = ["mlp", "gru"]
HIDDEN_SIZES = [32, 64]

LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 15        # early stopping: epochs without validation improvement
SEED = 42

# Choosing the best model (src/evaluate.py): highest mean over the classes of
# log(F1 + SELECTION_OFFSET) on the validation set. A class with no validation windows
# counts as F1 = 0, i.e. log(SELECTION_OFFSET). The log punishes a class near F1 = 0 much
# more than it rewards a class going from 0.9 to 1.0, so balanced models win.
SELECTION_OFFSET = 0.2


def model_name(arch: str, hidden: int, ws: int) -> str:
    """Short, unique name of one of the 16 models, e.g. 'gru_h64_ws15'."""
    return f"{arch}_h{hidden}_ws{ws}"
