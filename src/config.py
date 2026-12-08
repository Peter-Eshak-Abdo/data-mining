"""
config.py
---------
Central configuration for the whole project (paths, random seed, injection rates).
Changing a value here changes it everywhere (main.py, notebook, presentation).
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TABLES_DIR = OUTPUTS_DIR / "tables"

RAW_PATH = DATA_DIR / "raw_dataset.csv"
DIRTY_PATH = DATA_DIR / "dirty_dataset.csv"
CLEANED_PATH = DATA_DIR / "cleaned_dataset.csv"
RESULTS_PATH = OUTPUTS_DIR / "results_summary.json"

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
DATASET_NAME = "Breast Cancer Wisconsin (Diagnostic)"
KAGGLE_SLUG = "uciml/breast-cancer-wisconsin-data"
KAGGLE_URL = "https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data"
TARGET = "diagnosis"            # M = Malignant (خبيث) , B = Benign (حميد)
ID_COL = "id"                   # patient identifier -> irrelevant feature (dropped)
CATEGORICAL_COLS = ["size_category"]   # engineered categorical feature (Small/Medium/Large)
POSITIVE_LABEL = "M"

# ----------------------------------------------------------------------------
# Reproducibility & split
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ----------------------------------------------------------------------------
# Synthetic problem injection (dirty dataset)
# ----------------------------------------------------------------------------
MISSING_RATE = 0.06                 # ~6% missing per selected column
MISSING_COLUMNS = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "symmetry_mean", "radius_worst", "area_worst", "size_category",
]
INF_COLUMN = "fractal_dimension_mean"
N_INF_VALUES = 4                    # 2 x +inf , 2 x -inf
OUTLIER_RATE = 0.02                 # ~2% extreme values per selected column
OUTLIER_COLUMNS = [
    "radius_mean", "area_mean", "perimeter_mean",
    "smoothness_mean", "concavity_mean", "texture_worst",
]
NOISE_COLUMN = "texture_mean"
NOISE_STD_FRACTION = 0.15           # gaussian noise std = 15% of column std
N_DUPLICATES = 8

# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
IQR_K = 1.5
ZSCORE_THRESHOLD = 3.0
CORR_THRESHOLD = 0.95               # |r| above this => redundant feature
BINNING_COLUMN = NOISE_COLUMN
BINNING_DEMO_SIZE = 12
BINNING_DEMO_BINS = 3
PCA_VARIANCE_TARGET = 0.95

# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
DPI = 300
NAVY = "#1F3864"
BLUE = "#257DE0"
GRAY = "#7F8C8D"
GREEN = "#008A17"
ORANGE = "#F47230"
AQUA = "#00B894"
YELLOW = "#F2A600"
RED = "#EC4647"
# Validated categorical order (adjacent pairs pass CVD checks)
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, "#EE7FAC", GREEN, "#6A4CE2", RED]
CLASS_COLORS = {"B": BLUE, "M": ORANGE}


def ensure_dirs() -> None:
    """Create every output folder if it does not exist yet."""
    for d in (DATA_DIR, OUTPUTS_DIR, CHARTS_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
