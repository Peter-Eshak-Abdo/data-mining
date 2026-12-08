"""
data_loader.py
--------------
1) Loads the Breast Cancer Wisconsin (Diagnostic) dataset in the same layout as
   the Kaggle file (uciml/breast-cancer-wisconsin-data) and saves it to
   data/raw_dataset.csv.
2) Builds data/dirty_dataset.csv by *deliberately* injecting realistic data
   quality problems (missing values, +/-inf, outliers, noise, duplicates) so the
   preprocessing stage can prove that it detects and fixes them.

Source priority for the raw data:
    a) data/raw_dataset.csv already exists          -> reuse it
    b) Kaggle CSV "data.csv" placed in data/        -> convert it
    c) kagglehub is installed + internet available  -> download from Kaggle
    d) scikit-learn bundled copy of the same UCI/Kaggle dataset (offline, always works)
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from . import config as C

# Kaggle column order (spaces replaced by "_" e.g. "concave points_mean" -> "concave_points_mean")
_BASE = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
         "concavity", "concave_points", "symmetry", "fractal_dimension"]
FEATURE_COLUMNS = ([f"{b}_mean" for b in _BASE] + [f"{b}_se" for b in _BASE]
                   + [f"{b}_worst" for b in _BASE])


# ---------------------------------------------------------------------------
# Raw dataset
# ---------------------------------------------------------------------------
def _from_kaggle_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]          # Kaggle has an empty last column
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df[[C.ID_COL, C.TARGET] + FEATURE_COLUMNS]


def _from_sklearn() -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    rename = {}
    for col in X.columns:
        c = col.replace("concave points", "concave_points").replace("fractal dimension", "fractal_dimension")
        if c.startswith("mean "):
            rename[col] = c[5:].replace(" ", "_") + "_mean"
        elif c.startswith("worst "):
            rename[col] = c[6:].replace(" ", "_") + "_worst"
        elif c.endswith(" error"):
            rename[col] = c[:-6].replace(" ", "_") + "_se"
    X = X.rename(columns=rename)[FEATURE_COLUMNS]
    # sklearn encodes 0 = malignant, 1 = benign  ->  Kaggle uses "M" / "B"
    diagnosis = bunch.target.map({0: "M", 1: "B"})
    ids = np.arange(100001, 100001 + len(X))                       # patient identifier
    df = pd.concat([pd.Series(ids, name=C.ID_COL), diagnosis.rename(C.TARGET), X], axis=1)
    return df


def load_raw_dataset(force_rebuild: bool = False) -> tuple[pd.DataFrame, str]:
    """Return (raw_df, source_description) and make sure data/raw_dataset.csv exists."""
    C.ensure_dirs()
    source_file = C.DATA_DIR / "raw_source.txt"
    if C.RAW_PATH.exists() and not force_rebuild:
        source = source_file.read_text(encoding="utf-8").strip() if source_file.exists() else "data/raw_dataset.csv"
        return pd.read_csv(C.RAW_PATH), source

    kaggle_csv = C.DATA_DIR / "data.csv"
    if kaggle_csv.exists():
        df, source = _from_kaggle_csv(kaggle_csv), "Kaggle CSV (data/data.csv)"
    else:
        df, source = None, ""
        try:  # optional online download
            import kagglehub  # type: ignore
            folder = kagglehub.dataset_download(C.KAGGLE_SLUG)
            shutil.copy(f"{folder}/data.csv", kaggle_csv)
            df, source = _from_kaggle_csv(kaggle_csv), "Kaggle (kagglehub download)"
        except Exception:
            df, source = _from_sklearn(), "scikit-learn bundled copy of the UCI/Kaggle WDBC dataset"
    df.to_csv(C.RAW_PATH, index=False)
    source_file.write_text(source, encoding="utf-8")
    return df, source


# ---------------------------------------------------------------------------
# Feature engineering (adds one real categorical column)
# ---------------------------------------------------------------------------
def add_size_category(df: pd.DataFrame) -> pd.DataFrame:
    """Tumour size class from radius_mean -> Small (<12) / Medium (12-15) / Large (>15).
    Gives the dataset a genuine categorical feature so we can demonstrate
    Mode imputation and One-Hot Encoding."""
    out = df.copy()
    out["size_category"] = pd.cut(out["radius_mean"], bins=[0, 12, 15, np.inf],
                                  labels=["Small", "Medium", "Large"]).astype(str)
    return out


# ---------------------------------------------------------------------------
# Dirty dataset
# ---------------------------------------------------------------------------
def make_dirty_dataset(raw: pd.DataFrame, seed: int = C.RANDOM_STATE) -> tuple[pd.DataFrame, dict]:
    """Inject missing values, +/-inf, outliers, gaussian noise and duplicate rows."""
    rng = np.random.default_rng(seed)
    df = add_size_category(raw)
    n = len(df)
    log: dict = {"rows_before_injection": int(n)}

    # 1) Noise on one numeric column (later smoothed with Binning)
    std = df[C.NOISE_COLUMN].std()
    noise = rng.normal(0, C.NOISE_STD_FRACTION * std, size=n)
    df[C.NOISE_COLUMN] = (df[C.NOISE_COLUMN] + noise).round(2)
    log["noise"] = {"column": C.NOISE_COLUMN, "noise_std": round(float(C.NOISE_STD_FRACTION * std), 4),
                    "rows_affected": int(n)}

    # 2) Outliers: extremely large values (3x-6x the max) or impossible negative values
    log["outliers"] = {}
    n_out = max(1, int(round(C.OUTLIER_RATE * n)))
    for col in C.OUTLIER_COLUMNS:
        idx = rng.choice(n, size=n_out, replace=False)
        col_max = df[col].max()
        values = col_max * rng.uniform(3, 6, size=n_out)
        neg_mask = rng.random(n_out) < 0.25                       # ~25% impossible negatives
        values[neg_mask] = -df[col].median() * rng.uniform(1, 3, size=neg_mask.sum())
        df.loc[idx, col] = np.round(values, 5)
        log["outliers"][col] = int(n_out)

    # 3) Missing values (numeric + categorical)
    log["missing"] = {}
    n_miss = int(round(C.MISSING_RATE * n))
    for col in C.MISSING_COLUMNS:
        idx = rng.choice(n, size=n_miss, replace=False)
        df.loc[idx, col] = np.nan
        log["missing"][col] = int(n_miss)

    # 4) +inf / -inf (e.g. division-by-zero errors in a measuring device export)
    idx = rng.choice(n, size=C.N_INF_VALUES, replace=False)
    half = C.N_INF_VALUES // 2
    df.loc[idx[:half], C.INF_COLUMN] = np.inf
    df.loc[idx[half:], C.INF_COLUMN] = -np.inf
    log["infinite"] = {C.INF_COLUMN: int(C.N_INF_VALUES)}

    # 5) Duplicate rows
    dup_idx = rng.choice(n, size=C.N_DUPLICATES, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    log["duplicates"] = int(C.N_DUPLICATES)

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle
    log["rows_after_injection"] = int(len(df))
    log["total_missing_cells"] = int(df.isna().sum().sum())
    log["total_outliers_injected"] = int(sum(log["outliers"].values()))
    return df, log


def build_datasets(force_rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create/load raw + dirty datasets and save them to data/."""
    raw, source = load_raw_dataset(force_rebuild=force_rebuild)
    dirty, log = make_dirty_dataset(raw)
    dirty.to_csv(C.DIRTY_PATH, index=False)
    log["source"] = source
    with open(C.OUTPUTS_DIR / "injection_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return raw, dirty, log
