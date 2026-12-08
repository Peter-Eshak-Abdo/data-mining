"""
preprocessing.py
----------------
Everything between "dirty data" and "model-ready data":

* Dataset description & descriptive statistics (Mean, Median, Mode, Range,
  Mid-Range, Q1/Q2/Q3, IQR, Variance, Std)          -> section topics
* Data audit (missing, +/-inf, duplicates, outliers by IQR and by Z-score)
* Missing values  : Median for numeric (robust to outliers), Mode for categorical
* Outliers        : IQR rule  Lower = Q1 - 1.5*IQR , Upper = Q3 + 1.5*IQR -> Capping
* Noise           : Binning (equal-frequency) + smoothing by bin Mean / Median / Boundary
* Normalization   : Min-Max [0,1] , Z-Score , Decimal Scaling v' = v / 10^j
* Feature analysis: Correlation matrix, redundant-feature removal, PCA
* Distances       : Euclidean, Manhattan, Cosine similarity

Leakage-free design: every statistic that is *learned* (medians, modes, IQR
bounds, correlation filter, scaler, one-hot categories) lives inside sklearn
transformers that are fitted on the TRAIN split only and then applied to TEST.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from . import config as C


# =============================================================================
# 1. Description & statistics
# =============================================================================
def describe_dataset(df: pd.DataFrame) -> dict:
    """Rows, columns, dtypes and target distribution."""
    target_counts = df[C.TARGET].value_counts()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": int(df.select_dtypes(include=np.number).shape[1]),
        "categorical_columns": int(df.select_dtypes(exclude=np.number).shape[1]),
        "dtypes": {k: int(v) for k, v in df.dtypes.astype(str).value_counts().items()},
        "target_counts": {k: int(v) for k, v in target_counts.items()},
        "target_percent": {k: round(float(v) * 100, 2)
                           for k, v in df[C.TARGET].value_counts(normalize=True).items()},
    }


def compute_statistics(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Central tendency + dispersion measures taught in the sections."""
    rows = []
    for col in columns:
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
        rows.append({
            "Feature": col,
            "Mean": s.mean(),
            "Median": s.median(),
            "Mode": s.mode().iloc[0],
            "Min": s.min(),
            "Max": s.max(),
            "Range": s.max() - s.min(),
            "Mid-Range": (s.max() + s.min()) / 2,
            "Q1": q1, "Q2": q2, "Q3": q3,
            "IQR": q3 - q1,
            "Variance": s.var(),
            "Std": s.std(),
        })
    return pd.DataFrame(rows).set_index("Feature")


# =============================================================================
# 2. Audit (before cleaning)
# =============================================================================
def audit_missing(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=np.number)
    out = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
        "inf_count": pd.Series({c: int(np.isinf(num[c]).sum()) for c in num.columns}),
    }).fillna(0)
    out["inf_count"] = out["inf_count"].astype(int)
    return out[(out.missing_count > 0) | (out.inf_count > 0)].sort_values("missing_count", ascending=False)


def iqr_bounds(series: pd.Series, k: float = C.IQR_K) -> dict:
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return {"Q1": q1, "Q3": q3, "IQR": iqr, "Lower": q1 - k * iqr, "Upper": q3 + k * iqr}


def detect_outliers_iqr(df: pd.DataFrame, columns: list[str], k: float = C.IQR_K) -> pd.DataFrame:
    rows = []
    for col in columns:
        b = iqr_bounds(df[col], k)
        s = df[col].replace([np.inf, -np.inf], np.nan)
        rows.append({"Feature": col, **b,
                     "n_low": int((s < b["Lower"]).sum()),
                     "n_high": int((s > b["Upper"]).sum()),
                     "n_outliers": int(((s < b["Lower"]) | (s > b["Upper"])).sum())})
    return pd.DataFrame(rows).set_index("Feature")


def detect_outliers_zscore(df: pd.DataFrame, columns: list[str],
                           threshold: float = C.ZSCORE_THRESHOLD) -> pd.Series:
    """Standard-deviation rule: |x - mean| > threshold * std."""
    counts = {}
    for col in columns:
        s = df[col].replace([np.inf, -np.inf], np.nan)
        z = (s - s.mean()) / s.std()
        counts[col] = int((z.abs() > threshold).sum())
    return pd.Series(counts, name="n_outliers_zscore")


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    return out, before - len(out)


# =============================================================================
# 3. Custom sklearn transformers (fit on TRAIN only)
# =============================================================================
class _NamesMixin:
    def _store_names(self, X):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else None
        self.n_features_in_ = np.asarray(X).shape[1]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = (self.feature_names_in_ if getattr(self, "feature_names_in_", None) is not None
                              else [f"x{i}" for i in range(self.n_features_in_)])
        return np.asarray(input_features, dtype=object)


class InvalidToNaN(_NamesMixin, BaseEstimator, TransformerMixin):
    """Replace +inf / -inf and physically impossible negative measurements with NaN
    (all WDBC features are sizes/ratios >= 0) so the imputer can handle them."""

    def __init__(self, non_negative: bool = True):
        self.non_negative = non_negative

    def fit(self, X, y=None):
        self._store_names(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        X[np.isinf(X)] = np.nan
        if self.non_negative:
            X[X < 0] = np.nan
        return X


class IQRCapper(_NamesMixin, BaseEstimator, TransformerMixin):
    """Winsorization with the IQR rule. Bounds are learned on TRAIN only."""

    def __init__(self, k: float = C.IQR_K):
        self.k = k

    def fit(self, X, y=None):
        self._store_names(X)
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        self.n_capped_fit_ = int(((X < self.lower_) | (X > self.upper_)).sum())
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class CorrelationFilter(_NamesMixin, BaseEstimator, TransformerMixin):
    """Drop redundant features whose |Pearson r| with an earlier feature > threshold."""

    def __init__(self, threshold: float = C.CORR_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        self._store_names(X)
        X = np.asarray(X, dtype=float)
        corr = np.abs(np.corrcoef(X, rowvar=False))
        p = corr.shape[0]
        drop = set()
        for i in range(p):
            if i in drop:
                continue
            for j in range(i + 1, p):
                if j not in drop and corr[i, j] > self.threshold:
                    drop.add(j)
        self.keep_idx_ = np.array([i for i in range(p) if i not in drop])
        self.drop_idx_ = np.array(sorted(drop))
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_idx_]

    def get_feature_names_out(self, input_features=None):
        return super().get_feature_names_out(input_features)[self.keep_idx_]


class DecimalScaler(_NamesMixin, BaseEstimator, TransformerMixin):
    """Decimal scaling: v' = v / 10^j , j = smallest integer with max(|v'|) < 1."""

    def fit(self, X, y=None):
        self._store_names(X)
        X = np.asarray(X, dtype=float)
        max_abs = np.nanmax(np.abs(X), axis=0)
        with np.errstate(divide="ignore"):
            j = np.where(max_abs > 0, np.floor(np.log10(max_abs)) + 1, 0)
        self.j_ = np.maximum(j, 0).astype(int)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) / (10.0 ** self.j_)


def make_scaler(name: str | None):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(),
            "decimal": DecimalScaler(), None: "passthrough", "none": "passthrough"}[name]


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str],
                       scaler: str | None = "standard", corr_filter: bool = True,
                       numeric_strategy: str = "median") -> ColumnTransformer:
    """Leakage-free preprocessing: fit on X_train, transform X_train / X_test."""
    num_steps = [
        ("invalid_to_nan", InvalidToNaN()),
        ("impute", SimpleImputer(strategy=numeric_strategy)),
        ("iqr_capping", IQRCapper(k=C.IQR_K)),
    ]
    if corr_filter:
        num_steps.append(("correlation_filter", CorrelationFilter(C.CORR_THRESHOLD)))
    num_steps.append(("scale", make_scaler(scaler)))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_cols),
        ("cat", Pipeline(cat_steps), categorical_cols),
    ], remainder="drop", verbose_feature_names_out=False)


# =============================================================================
# 4. Full-dataset cleaning (for data/cleaned_dataset.csv and before/after charts)
# =============================================================================
def clean_full_dataset(dirty: pd.DataFrame, numeric_cols: list[str],
                       categorical_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Readable cleaned copy in original units (no scaling/encoding).
    NOTE: used for reporting/visualisation; models use build_preprocessor()
    fitted on the training split only."""
    report = {}
    df, n_dup = remove_duplicates(dirty)
    report["duplicates_removed"] = int(n_dup)
    df = df.drop(columns=[C.ID_COL])
    report["irrelevant_dropped"] = [C.ID_COL]

    n_inf = int(np.isinf(df[numeric_cols]).sum().sum())
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    report["inf_replaced"] = n_inf
    # Domain rule: a size / ratio measurement can never be negative -> invalid -> NaN
    neg = df[numeric_cols] < 0
    report["negative_invalid"] = {c: int(v) for c, v in neg.sum().items() if v > 0}
    report["negative_invalid_total"] = int(neg.sum().sum())
    df[numeric_cols] = df[numeric_cols].mask(neg)

    report["missing_before"] = int(df.isna().sum().sum())
    # Mean vs Median before imputing (shows why Median is chosen when outliers exist)
    report["mean_vs_median"] = {c: {"mean": float(df[c].mean()), "median": float(df[c].median())}
                                for c in C.OUTLIER_COLUMNS if c in numeric_cols}
    num_imp = SimpleImputer(strategy="median").fit(df[numeric_cols])
    df[numeric_cols] = num_imp.transform(df[numeric_cols])
    cat_imp = SimpleImputer(strategy="most_frequent").fit(df[categorical_cols])
    df[categorical_cols] = cat_imp.transform(df[categorical_cols])
    report["categorical_mode"] = {c: str(v) for c, v in zip(categorical_cols, cat_imp.statistics_)}
    report["missing_after"] = int(df.isna().sum().sum())

    capper = IQRCapper().fit(df[numeric_cols])
    report["outliers_capped"] = int(capper.n_capped_fit_)
    df[numeric_cols] = capper.transform(df[numeric_cols])
    return df, report


# =============================================================================
# 5. Binning (noise smoothing)
# =============================================================================
def equal_frequency_bins(sorted_values: np.ndarray, n_bins: int) -> list[np.ndarray]:
    return [np.asarray(b) for b in np.array_split(np.sort(sorted_values), n_bins)]


def smooth_by_bin_means(bins):
    return [np.full(len(b), b.mean()) for b in bins]


def smooth_by_bin_median(bins):
    return [np.full(len(b), np.median(b)) for b in bins]


def smooth_by_bin_boundaries(bins):
    out = []
    for b in bins:
        lo, hi = b.min(), b.max()
        out.append(np.where(np.abs(b - lo) <= np.abs(b - hi), lo, hi))
    return out


def binning_demo(df: pd.DataFrame, column: str = C.BINNING_COLUMN, size: int = C.BINNING_DEMO_SIZE,
                 n_bins: int = C.BINNING_DEMO_BINS, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Textbook example on a small sorted sample (like the section sheet)."""
    values = (df[column].dropna().sample(size, random_state=seed).round(1).sort_values().to_numpy())
    bins = equal_frequency_bins(values, n_bins)
    rows = []
    for name, fn in [("Original (sorted)", None), ("By Bin Mean", smooth_by_bin_means),
                     ("By Bin Median", smooth_by_bin_median), ("By Bin Boundary", smooth_by_bin_boundaries)]:
        smoothed = bins if fn is None else fn(bins)
        for i, b in enumerate(smoothed, 1):
            rows.append({"Method": name, "Bin": f"Bin {i}",
                         "Values": ", ".join(f"{v:.2f}" for v in b)})
    return pd.DataFrame(rows)


def smooth_column(series: pd.Series, bin_size: int, method: str = "mean") -> pd.Series:
    """Equal-frequency binning on the whole column (index-preserving)."""
    s = series.copy()
    order = s.sort_values().index
    n_bins = int(np.ceil(len(order) / bin_size))
    fn = {"mean": smooth_by_bin_means, "median": smooth_by_bin_median,
          "boundary": smooth_by_bin_boundaries}[method]
    groups = np.array_split(order.to_numpy(), n_bins)
    smoothed = fn([s.loc[g].to_numpy() for g in groups])
    for g, v in zip(groups, smoothed):
        s.loc[g] = v
    return s


# =============================================================================
# 6. Normalization comparison (section formulas, implemented by hand)
# =============================================================================
def min_max_normalize(s: pd.Series, new_min=0.0, new_max=1.0) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) * (new_max - new_min) + new_min


def z_score_normalize(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def decimal_scaling(s: pd.Series) -> tuple[pd.Series, int]:
    max_abs = s.abs().max()
    j = int(np.floor(np.log10(max_abs)) + 1) if max_abs > 0 else 0
    j = max(j, 0)
    return s / (10 ** j), j


def normalization_comparison(df: pd.DataFrame, columns: list[str], n_rows: int = 5) -> dict:
    sample_rows, summary = [], []
    for col in columns:
        s = df[col]
        mm, zs, (ds, j) = min_max_normalize(s), z_score_normalize(s), decimal_scaling(s)
        summary.append({"Feature": col, "Original min": s.min(), "Original max": s.max(),
                        "Min-Max range": f"[{mm.min():.2f}, {mm.max():.2f}]",
                        "Z-Score mean / std": f"{zs.mean():.2f} / {zs.std(ddof=0):.2f}",
                        "Decimal j": j, "Decimal range": f"[{ds.min():.4f}, {ds.max():.4f}]"})
        for i in range(n_rows):
            sample_rows.append({"Feature": col, "Row": i, "Original": s.iloc[i],
                                "Min-Max": mm.iloc[i], "Z-Score": zs.iloc[i], "Decimal": ds.iloc[i]})
    return {"summary": pd.DataFrame(summary).set_index("Feature"),
            "samples": pd.DataFrame(sample_rows)}


# =============================================================================
# 7. Correlation & PCA
# =============================================================================
def correlation_analysis(df: pd.DataFrame, columns: list[str],
                         threshold: float = C.CORR_THRESHOLD) -> dict:
    corr = df[columns].corr()
    pairs = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            if abs(corr.loc[a, b]) > threshold:
                pairs.append((a, b, round(float(corr.loc[a, b]), 4)))
    pairs.sort(key=lambda t: -abs(t[2]))
    return {"matrix": corr, "redundant_pairs": pairs}


def pca_analysis(X_scaled: np.ndarray, target: float = C.PCA_VARIANCE_TARGET) -> dict:
    pca = PCA(random_state=C.RANDOM_STATE).fit(X_scaled)
    ratio = pca.explained_variance_ratio_
    cum = np.cumsum(ratio)
    n95 = int(np.searchsorted(cum, target) + 1)
    return {"explained_ratio": ratio, "cumulative": cum, "n_components_95": n95,
            "pc1": float(ratio[0]), "pc2": float(ratio[1]), "n_features": int(X_scaled.shape[1])}


# =============================================================================
# 8. Distance & similarity metrics
# =============================================================================
def euclidean_distance(a, b) -> float:
    return float(np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2)))


def manhattan_distance(a, b) -> float:
    return float(np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def cosine_similarity(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def distance_demo(X_scaled: np.ndarray, y: np.ndarray, labels: np.ndarray) -> dict:
    """Pick one query patient + its nearest same-class and a different-class patient."""
    q = 0
    same = [i for i in range(1, len(y)) if y[i] == y[q]]
    diff = [i for i in range(1, len(y)) if y[i] != y[q]]
    near_same = min(same, key=lambda i: euclidean_distance(X_scaled[q], X_scaled[i]))
    near_diff = min(diff, key=lambda i: euclidean_distance(X_scaled[q], X_scaled[i]))
    rows = []
    for name, i in [("Nearest same class", near_same), ("Nearest other class", near_diff)]:
        rows.append({"Pair": f"Query({labels[y[q]]}) vs {name}({labels[y[i]]})",
                     "Euclidean": euclidean_distance(X_scaled[q], X_scaled[i]),
                     "Manhattan": manhattan_distance(X_scaled[q], X_scaled[i]),
                     "Cosine similarity": cosine_similarity(X_scaled[q], X_scaled[i])})
    return {"table": pd.DataFrame(rows).set_index("Pair"),
            "query_class": labels[y[q]]}
