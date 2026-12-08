# Code Architecture

## 1. Data flow

```text
                 ┌──────────────────────┐
 Kaggle / sklearn│  data_loader.py      │  raw_dataset.csv (569 × 32)
 ───────────────►│  load_raw_dataset()  │──────────────┐
                 │  make_dirty_dataset()│  dirty_dataset.csv (577 × 33)
                 └──────────────────────┘              │
                                                       ▼
                 ┌─────────────────────────────────────────────────────┐
                 │ preprocessing.py                                    │
                 │  describe / statistics / audit / IQR / z-score      │
                 │  clean_full_dataset()  → cleaned_dataset.csv        │
                 │  binning, normalization, correlation, PCA, distances│
                 │  build_preprocessor()  → leakage-free ColumnTransformer
                 └─────────────────────────────────────────────────────┘
                                                       │ X_train / X_test (stratified 80/20)
                                                       ▼
                 ┌─────────────────────────────────────────────────────┐
                 │ models.py                                           │
                 │  Pipeline(preprocessor → classifier) × 6            │
                 │  tune_knn, tune_decision_tree, evaluate_pipeline    │
                 │  5-fold CV, confusion matrix, ROC, before/after     │
                 └─────────────────────────────────────────────────────┘
                          │                              │
                          ▼                              ▼
             visualization.py (27 PNG, 300 DPI)   reporting.py (docs/*.md)
                          │                              │
                          └──────────► outputs/results_summary.json ◄──┘
                                                       │
                       presentation/generate_presentation.py → Data_Mining_Project.pptx
```

`pipeline.py` glues everything together as **7 steps** that share a `state` dict.
`main.py` runs them all; the notebook runs them one by one and shows the outputs in between.

## 2. The leakage-free preprocessing pipeline

```text
ColumnTransformer
├── num  (30 numeric columns)
│   ├── InvalidToNaN        ±inf and impossible negatives → NaN
│   ├── SimpleImputer       strategy = "median"       (fit on train)
│   ├── IQRCapper           clip to [Q1 − 1.5·IQR, Q3 + 1.5·IQR] (bounds from train)
│   ├── CorrelationFilter   drop features with |r| > 0.95 (decided on train)
│   └── StandardScaler      Z-score (mean/std from train)
└── cat  (size_category)
    ├── SimpleImputer       strategy = "most_frequent"  (Mode)
    └── OneHotEncoder       handle_unknown = "ignore"
```

Wrapped as `Pipeline([("prep", preprocessor), ("clf", model)])`, so `cross_val_score` re-fits the
**whole** preprocessing inside each fold. The target is encoded with `LabelEncoder` fitted on `y_train` only.

## 3. Modules and functions

### `src/config.py`
Paths, `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, `CV_FOLDS = 5`, injection rates, IQR k = 1.5, correlation
threshold 0.95, PCA target 95%, chart colours, `ensure_dirs()`.

### `src/data_loader.py`
| Function | Purpose |
|---|---|
| `load_raw_dataset()` | Kaggle CSV / kagglehub / sklearn copy → `data/raw_dataset.csv` (Kaggle column names) |
| `add_size_category(df)` | Engineered categorical feature: Small (<12) / Medium (12–15) / Large (>15) from `radius_mean` |
| `make_dirty_dataset(raw)` | Injects noise, outliers, missing values (numeric + categorical), ±inf, duplicates; returns a log |
| `build_datasets()` | Runs the above, saves `dirty_dataset.csv` and `outputs/injection_log.json` |

### `src/preprocessing.py`
| Function / class | Purpose |
|---|---|
| `describe_dataset`, `compute_statistics` | Rows, columns, dtypes, target distribution; Mean, Median, Mode, Min, Max, Range, Mid-Range, Q1–Q3, IQR, Variance, Std |
| `audit_missing`, `remove_duplicates` | NaN / inf counts per column, duplicate removal |
| `iqr_bounds`, `detect_outliers_iqr`, `detect_outliers_zscore` | Outlier detection (IQR rule and Std-Dev rule) |
| `InvalidToNaN`, `IQRCapper`, `CorrelationFilter`, `DecimalScaler` | Custom scikit-learn transformers (fit / transform) |
| `build_preprocessor` | The ColumnTransformer above (scaler can be `standard`, `minmax`, `decimal`, `None`) |
| `clean_full_dataset` | Readable cleaned copy for reporting/charts → `cleaned_dataset.csv` |
| `equal_frequency_bins`, `smooth_by_bin_means/median/boundaries`, `binning_demo`, `smooth_column` | Binning |
| `min_max_normalize`, `z_score_normalize`, `decimal_scaling`, `normalization_comparison` | Section formulas by hand |
| `correlation_analysis`, `pca_analysis` | Correlation matrix + redundant pairs; PCA explained variance |
| `euclidean_distance`, `manhattan_distance`, `cosine_similarity`, `distance_demo` | Distance metrics |

### `src/models.py`
| Function | Purpose |
|---|---|
| `sqrt_k(n)` | Doctor's rule K = round(√N), made odd |
| `tune_knn` | K = 1…41 (odd) with 5-fold CV on train; test curve only for illustration |
| `tune_decision_tree` | GridSearchCV over criterion × max_depth × min_samples_leaf |
| `build_models` | The 6 classifiers |
| `evaluate_pipeline` | Accuracy, macro P/R/F1, malignant recall, ROC-AUC, confusion matrix, classification report, train accuracy, 5-fold CV |
| `comparison_table`, `pick_best` | Summary table; best = highest F1 → accuracy → CV mean |
| `naive_matrix`, `before_after_scores` | "Before preprocessing" baseline |

### `src/visualization.py`
One function per chart; every chart is saved with `dpi=300`, white background, to `outputs/charts/`.

### `src/pipeline.py`
`step_1_load_and_describe` → `step_2_audit` → `step_3_clean` → `step_4_transform_and_split` →
`step_5_models` → `step_6_before_after` → `step_7_save` (writes `results_summary.json`, tables, reports).

### `src/reporting.py`
Generates `docs/preprocessing_report.md` and `docs/models_evaluation.md` from the real results.

### `notebooks/build_notebook.py`
Creates the Colab notebook from the current `src/` files (`%%writefile` cells) + step-by-step analysis cells.

### `presentation/generate_presentation.py`
python-pptx script: 16 slides, 16:9, white background, real charts (aspect ratio preserved) and real numbers
read from `results_summary.json`; Egyptian-Arabic speaker notes on every slide.

## 4. Outputs

| Path | Content |
|---|---|
| `outputs/charts/` | 27 PNG charts (300 DPI) |
| `outputs/tables/` | descriptive statistics, missing audit, IQR outliers, binning demo, normalization, distances, model comparison (CSV) |
| `outputs/results_summary.json` | every number used in the docs and the slides |
| `outputs/injection_log.json` | what was injected into the dirty data |
