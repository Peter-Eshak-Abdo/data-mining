# req.md — متطلبات الدكتور وحالة التنفيذ (Checklist)

> كل متطلب مربوط بمكانه في المشروع (الملف / الدالة / الشارت). كل الأرقام من `outputs/results_summary.json`.

## 1. اختيار الداتا سيت

| # | المتطلب | التنفيذ | الحالة |
|---|---|---|---|
| 1.1 | داتا Classification حقيقية من Kaggle | Breast Cancer Wisconsin (Diagnostic) — `uciml/breast-cancer-wisconsin-data` | ✅ |
| 1.2 | مختلفة عن مثال الدكتور `Drug.csv` | داتا طبية مختلفة (تشخيص أورام الثدي) | ✅ |
| 1.3 | Accuracy عالية (> 85%)، مش 40–50% | أحسن موديل SVM = **99.12%**، وأقل موديل Naive Bayes = 93.86% (الـ 6 كلهم فوق 85%) | ✅ |
| 1.4 | سكريبت يحمّل الداتا تلقائياً ويحفظها | `src/data_loader.py → load_raw_dataset()` → `data/raw_dataset.csv` | ✅ |
| 1.5 | وصف الداتا: المصدر، الصفوف، الأعمدة، الأنواع، توزيع الـ Target | `preprocessing.describe_dataset()` — 569 صف × 32 عمود، B = 357 / M = 212 — شارت `01_target_distribution.png` | ✅ |

## 2. حقن المشاكل (Dirty Data) — الدكتور قالت لو مفيش Missing/Outliers نعملهم بنفسنا

| # | المتطلب | التنفيذ | الحالة |
|---|---|---|---|
| 2.1 | Missing Values بنسبة 5–8% في أعمدة رقمية وفئوية | 6% في 10 أعمدة رقمية + العمود الفئوي `size_category` = 374 خلية — `make_dirty_dataset()` | ✅ |
| 2.2 | قيم `inf` / `-inf` | 4 قيم في `fractal_dimension_mean` | ✅ |
| 2.3 | Outliers (أرقام كبيرة جداً / غير منطقية) | 66 قيمة (3×–6× أكبر قيمة، أو قيم سالبة مستحيلة) في 6 أعمدة | ✅ |
| 2.4 | Noise بسيطة للـ Binning | Gaussian noise σ = 0.6452 على `texture_mean` | ✅ |
| 2.5 | (بونص) صفوف مكررة | 8 صفوف | ✅ |
| 2.6 | حفظ `data/dirty_dataset.csv` | 577 صف | ✅ |

## 3. الـ Preprocessing (كل السكاشن)

| # | المتطلب | المكان | الحالة |
|---|---|---|---|
| 3.1 | Mean, Median, Mode, Range, Mid-Range, Q1/Q2/Q3, IQR, Variance, Std | `compute_statistics()` → `outputs/tables/descriptive_statistics.csv` (30 عمود) | ✅ |
| 3.2 | عدد الـ Missing في كل عمود قبل التنظيف | `audit_missing()` → 376 NaN + 5 inf — `outputs/tables/missing_audit.csv` | ✅ |
| 3.3 | Missing Values Heatmap | `03_missing_values_heatmap.png` + `04_missing_values_bar.png` | ✅ |
| 3.4 | Boxplots قبل التنظيف | `05_boxplots_before.png` | ✅ |
| 3.5 | تعويض الرقمي بالـ Mean أو Median حسب وجود Outliers | Median (لأن فيه Outliers: Mean radius 16.20 مقابل Median 13.46) — `SimpleImputer(strategy="median")` | ✅ |
| 3.6 | تعويض الفئوي بالـ Mode | `SimpleImputer(strategy="most_frequent")` → "Medium" | ✅ |
| 3.7 | معالجة `np.inf` و `-np.inf` | `InvalidToNaN` (+ القيم السالبة المستحيلة 18 قيمة) | ✅ |
| 3.8 | Outliers بالـ IQR: `Q1 − 1.5·IQR` / `Q3 + 1.5·IQR` | `iqr_bounds()`, `detect_outliers_iqr()`, `IQRCapper` — 653 مكتشفة، 680 قيمة اتعملها Capping | ✅ |
| 3.9 | فحص بالـ Standard Deviation | `detect_outliers_zscore()` (|z| > 3) → 222 | ✅ |
| 3.10 | Boxplots بعد التنظيف للمقارنة | `06_boxplots_after.png`, `07_boxplots_before_vs_after.png` | ✅ |
| 3.11 | Binning: Smoothing by Bin Mean / Median / Boundary | `binning_demo()`, `smooth_by_bin_*()` → `08_binning_smoothing.png`, `outputs/tables/binning_demo.csv` | ✅ |
| 3.12 | Encoding بدون Data Leakage (fit على Train بس) | `LabelEncoder` للـ Target على `y_train`، `OneHotEncoder` جوه الـ Pipeline | ✅ |
| 3.13 | Min-Max [0,1] | `min_max_normalize()` | ✅ |
| 3.14 | Z-Score (`StandardScaler`) | `z_score_normalize()` + `StandardScaler` في الـ Pipeline | ✅ |
| 3.15 | Decimal Scaling `v' = v / 10^j` | `decimal_scaling()` + `DecimalScaler` (area_mean: j = 4) | ✅ |
| 3.16 | مقارنة الطرق الثلاثة | `normalization_comparison()` → `09_normalization_comparison.png`, `outputs/tables/normalization_*.csv` | ✅ |
| 3.17 | Scaling مناسب لـ KNN و SVM | Z-Score جوه كل Pipeline | ✅ |
| 3.18 | Correlation Matrix Heatmap | `10_correlation_heatmap.png` | ✅ |
| 3.19 | إزالة Irrelevant / Redundant features | `id` (irrelevant) + 4 أعمدة redundant (|r| > 0.95): perimeter_se, area_se, perimeter_worst, area_worst — `CorrelationFilter` | ✅ |
| 3.20 | PCA + Explained Variance + Curse of Dimensionality | `pca_analysis()` → 12 من 30 مكون = 95.19% — `11_pca_explained_variance.png`, `12_pca_2d_scatter.png`، و KNN + PCA = 98.25% | ✅ |
| 3.21 | Euclidean, Manhattan, Cosine Similarity | `distance_demo()` → `outputs/tables/distance_demo.csv` | ✅ |
| 3.22 | `train_test_split` مع `stratify=y` (80/20) | 455 / 114 | ✅ |
| 3.23 | `data/cleaned_dataset.csv` | 569 صف × 32 عمود، 0 Missing، 0 IQR outliers | ✅ |

## 4. الخوارزميات والتقييم

| # | المتطلب | التنفيذ | الحالة |
|---|---|---|---|
| 4.1 | KNN بـ `K = round(√N)` زي كود الدكتور | K = round(√455) = 21 → Test 99.12% | ✅ |
| 4.2 | بونص: Tuning لـ K + شارت Accuracy vs K | `tune_knn()` بالـ 5-fold CV → K = 3 — `13_knn_optimal_k.png` | ✅ |
| 4.3 | Naive Bayes (`GaussianNB`) | 93.86% | ✅ |
| 4.4 | Decision Tree + رسم الشجرة كاملة `plot_tree` | 96.49% — `14_decision_tree_full.png` | ✅ |
| 4.5 | Feature Importance (`feature_importances_`) | `15_feature_importance_dt.png` (+ Random Forest `15b_…`) | ✅ |
| 4.6 | بونص: Random Forest | 98.25% | ✅ |
| 4.7 | بونص: SVM و/أو Logistic Regression | الاتنين: SVM 99.12% ، LR 98.25% | ✅ |
| 4.8 | `classification_report` + Accuracy % + Macro Precision/Recall/F1 % + Confusion Matrix | `evaluate_pipeline()` — `docs/models_evaluation.md` + `15_confusion_matrix_*.png` + `16_confusion_matrices_all.png` | ✅ |
| 4.9 | 5-Fold Cross-Validation | `StratifiedKFold(5)` لكل موديل — `18_cross_validation.png` | ✅ |
| 4.10 | مقارنة قبل وبعد الـ Preprocessing | `step_6_before_after()` — `19_before_vs_after_preprocessing.png` (SVM +7.89) | ✅ |
| 4.11 | Model Comparison Grouped Bar Chart يحدد الأفضل | `17_model_comparison.png` (⭐ SVM) | ✅ |
| 4.12 | بونص: ROC curves | `20_roc_curves.png` | ✅ |
| 4.13 | كل الشارتات 300 DPI بخلفية بيضاء | `visualization.save()` | ✅ |

## 5. التسليم والمناقشة

| # | المتطلب | التنفيذ | الحالة |
|---|---|---|---|
| 5.1 | Notebook على Colab منفّذ بالـ Outputs للـ Screenshots | `notebooks/Data_Mining_Project_Colab.ipynb` (اتنفّذ بـ nbconvert، 0 errors) | ✅ |
| 5.2 | باوربوينت حقيقي بأرقام وشارتات حقيقية | `presentation/Data_Mining_Project.pptx` — 16 سلايد (validated) | ✅ |
| 5.3 | تصميم Printer-Friendly | خلفية بيضاء، كحلي/أزرق/رمادي + أخضر/برتقالي | ✅ |
| 5.4 | ورقة غلاف + جدول أسماء 8 طلاب | Slide 1 + `docs/capsule_print_checklist.md` | ✅ |
| 5.5 | تقسيمة العرض على 8 أفراد + أسئلة متوقعة | `presentation.md` + Slide 16 | ✅ |
| 5.6 | التسليم في فايل كبسولة | `docs/capsule_print_checklist.md` | ✅ |
| 5.7 | شرح بالمصري | `summary.md` | ✅ |
| 5.8 | تطابق الأرقام بين JSON / README / summary / presentation / pptx | كل الأرقام من `results_summary.json` (الـ pptx والتقارير بتتولد منه أوتوماتيك) | ✅ |

## 6. قواعد الجودة

- ✅ مفيش `LabelEncoder` منفصل على Train و Test، ومفيش `SimpleImputer` على الداتا كلها قبل التقسيم في الموديلات.
- ✅ `python main.py` اشتغل 100% (≈ 20 ثانية).
- ✅ النوتبوك اتنفّذ بـ `jupyter nbconvert --execute --inplace` بدون أي error.
- ✅ `generate_presentation.py` اشتغل والملف عدّى الـ validation.
