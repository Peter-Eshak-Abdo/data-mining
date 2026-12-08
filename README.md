# 🩺 Data Mining Project — Breast Cancer Diagnosis (Wisconsin Diagnostic)

End-to-end Data Mining project for the **Data Mining** course (Faculty of Computers & Information):
a real Kaggle medical dataset is deliberately "damaged", then cleaned with every preprocessing
technique from the sections, and 6 classification algorithms are trained, validated and compared.

| | |
|---|---|
| **Dataset** | Breast Cancer Wisconsin (Diagnostic) — Kaggle [`uciml/breast-cancer-wisconsin-data`](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) |
| **Size** | 569 patients × 32 columns (`id`, `diagnosis`, 30 numeric features) |
| **Target** | `diagnosis`: Benign (B) = 357 (62.74%) · Malignant (M) = 212 (37.26%) |
| **Best model** | **SVM (RBF)** — Accuracy **99.12%**, F1 **99.06%**, 5-fold CV **96.70% ± 0.70%**, malignant recall **100%** |
| **Run time** | ≈ 20 seconds on a laptop (`python main.py`) |

---

## 1. Results (real numbers from `outputs/results_summary.json`)

Test set = 114 patients (72 B / 42 M). Macro-averaged precision / recall / F1.

| Model | Type | Accuracy | Precision | Recall | F1 | 5-fold CV (train) |
|---|---|---|---|---|---|---|
| KNN (K = 3, tuned by CV) | Core | 97.37% | 96.67% | 97.92% | 97.21% | 96.26% ± 1.49 |
| Naive Bayes (Gaussian) | Core | 93.86% | 93.00% | 94.15% | 93.49% | 91.87% ± 2.47 |
| Decision Tree (entropy, depth 3) | Core | 96.49% | 97.37% | 95.24% | 96.15% | 94.51% ± 2.20 |
| Random Forest (300 trees) | Bonus | 98.25% | 98.12% | 98.12% | 98.12% | 94.95% ± 1.79 |
| **SVM (RBF)** ⭐ | Bonus | **99.12%** | **98.84%** | **99.31%** | **99.06%** | **96.70% ± 0.70** |
| Logistic Regression | Bonus | 98.25% | 98.12% | 98.12% | 98.12% | 96.26% ± 2.04 |

**Impact of preprocessing** (same split & models; "before" = dirty data with NaN/inf → 0, no outlier handling, no scaling):

| Model | Before | After | Gain |
|---|---|---|---|
| KNN | 92.98% | 97.37% | +4.39 |
| Naive Bayes | 92.98% | 93.86% | +0.88 |
| Decision Tree | 94.74% | 96.49% | +1.75 |
| Random Forest | 96.49% | 98.25% | +1.75 |
| SVM | 91.23% | 99.12% | **+7.89** |
| Logistic Regression | 93.86% | 98.25% | +4.39 |

![Model comparison](outputs/charts/17_model_comparison.png)

---

## 2. What the project does

1. **Load** the Kaggle dataset (`data/raw_dataset.csv`).
2. **Inject problems** on purpose → `data/dirty_dataset.csv`: 374 missing cells (~6%, 10 numeric + 1 categorical column),
   4 ±inf values, 66 outliers (3–6× the max or impossible negatives), Gaussian noise on `texture_mean`, 8 duplicate rows.
3. **Describe & audit**: Mean, Median, Mode, Range, Mid-Range, Q1/Q2/Q3, IQR, Variance, Std; missing heatmap;
   outliers by IQR (653) and Std-Dev rule |z| > 3 (222).
4. **Clean**: duplicates (8), `id` dropped, ±inf (4) and impossible negatives (18) → NaN, Median imputation for numeric /
   Mode for categorical (396 → 0 missing), IQR capping (680 values) → `data/cleaned_dataset.csv`.
5. **Noise**: equal-frequency Binning with smoothing by bin Mean / Median / Boundary.
6. **Transform**: Min-Max vs Z-Score vs Decimal scaling; `LabelEncoder` (target) + `OneHotEncoder` (`size_category`).
7. **Reduce**: correlation heatmap, removal of 4 redundant features (|r| > 0.95), PCA (12 of 30 components keep 95.19%).
8. **Distances**: Euclidean, Manhattan, Cosine similarity (link to KNN).
9. **Split**: 80/20 stratified (455 / 114).
10. **Models**: KNN (√N rule K = 21 + CV tuning), Naive Bayes, Decision Tree (full tree + feature importance),
    Random Forest, SVM, Logistic Regression; classification report, confusion matrix, ROC-AUC, 5-fold CV.
11. **Compare** all models and pick the winner.

**No data leakage:** every learned statistic (medians, mode, IQR bounds, correlation filter, scaler, one-hot
categories, label encoder) is fitted on the training split only, inside a scikit-learn `Pipeline` that is
re-fitted inside every CV fold.

---

## 3. Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py                                  # data + charts + results + reports
python presentation/generate_presentation.py    # builds the PowerPoint
```

Google Colab: upload `notebooks/Data_Mining_Project_Colab.ipynb` → *Runtime → Run all*. Details: [`run.md`](run.md).

---

## 4. Project structure

```text
data-mining-project/
├── data/                     raw_dataset.csv · dirty_dataset.csv · cleaned_dataset.csv
├── src/
│   ├── config.py             paths, seed, injection rates, colours
│   ├── data_loader.py        load Kaggle data + inject problems
│   ├── preprocessing.py      statistics, audit, IQR, binning, scaling, encoders, PCA, distances
│   ├── models.py             6 classifiers, tuning, evaluation, cross-validation, before/after
│   ├── visualization.py      27 charts (PNG, 300 DPI, white background)
│   ├── pipeline.py           the 7 steps used by main.py and the notebook
│   └── reporting.py          writes docs/preprocessing_report.md and docs/models_evaluation.md
├── notebooks/                Data_Mining_Project_Colab.ipynb (executed, with outputs) · build_notebook.py
├── outputs/                  charts/*.png · tables/*.csv · results_summary.json · injection_log.json
├── presentation/             generate_presentation.py · Data_Mining_Project.pptx (16 slides)
├── docs/                     architecture · preprocessing_report · models_evaluation · capsule_print_checklist
├── main.py                   one-command run
├── req.md                    doctor's requirements checklist
├── run.md                    how to run (local + Colab + troubleshooting)
├── summary.md                full explanation in Egyptian Arabic
└── presentation.md           8-member presentation split + scripts + expected questions
```

---

## 5. Documentation

| File | Content |
|---|---|
| [`req.md`](req.md) | Every requirement of the doctor → where it is implemented ✅ |
| [`run.md`](run.md) | First run, Colab, later runs, troubleshooting |
| [`summary.md`](summary.md) | شرح المشروع كله بالمصري |
| [`presentation.md`](presentation.md) | تقسيمة العرض على 8 أفراد + السكريبت + أسئلة الدكتور المتوقعة |
| [`docs/architecture.md`](docs/architecture.md) | Code architecture, modules and functions |
| [`docs/preprocessing_report.md`](docs/preprocessing_report.md) | Every preprocessing step with before/after numbers |
| [`docs/models_evaluation.md`](docs/models_evaluation.md) | Full reports, confusion matrices, CV and the verdict |
| [`docs/capsule_print_checklist.md`](docs/capsule_print_checklist.md) | Printing and capsule-file checklist |

---

## 6. Data source note

`src/data_loader.py` uses, in order: an existing `data/raw_dataset.csv` → the Kaggle file `data/data.csv` if you put it
there → `kagglehub` download (if installed and online) → the identical UCI/Kaggle WDBC copy bundled with scikit-learn
(offline, always works). The delivered results were produced from the scikit-learn copy (same 569 rows and 30
features as Kaggle; column names follow Kaggle, with `concave points_*` written as `concave_points_*`). Kaggle's file has
real patient IDs; the offline copy uses sequential IDs (100001…). The `id` column is dropped as irrelevant either way.
