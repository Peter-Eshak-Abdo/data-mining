# Models Evaluation Report

> Auto-generated from the real run on 2026-12-08. Test set = 114 patients ({'B': 72, 'M': 42}). Macro averages unless stated otherwise.

## 1. Summary table

| Model | Type | Accuracy % | Precision % | Recall % | F1 % | Malignant Recall % | ROC-AUC % | CV Mean % | CV Std % | Train Acc % |
|---|---|---|---|---|---|---|---|---|---|---|
| KNN | Core | 97.37 | 96.67 | 97.92 | 97.21 | 100.00 | 99.11 | 96.26 | 1.49 | 97.58 |
| Naive Bayes | Core | 93.86 | 93.00 | 94.15 | 93.49 | 95.24 | 98.73 | 91.87 | 2.47 | 92.31 |
| Decision Tree | Core | 96.49 | 97.37 | 95.24 | 96.15 | 90.48 | 98.54 | 94.51 | 2.20 | 96.70 |
| Random Forest | Bonus | 98.25 | 98.12 | 98.12 | 98.12 | 97.62 | 99.87 | 94.95 | 1.79 | 100.00 |
| SVM | Bonus | 99.12 | 98.84 | 99.31 | 99.06 | 100.00 | 99.97 | 96.70 | 0.70 | 98.24 |
| Logistic Regression | Bonus | 98.25 | 98.12 | 98.12 | 98.12 | 97.62 | 99.93 | 96.26 | 2.04 | 98.46 |

![Comparison](../outputs/charts/17_model_comparison.png)

## 2. Winner: **SVM**

- Test Accuracy **99.12%**, Precision 98.84%, Recall 99.31%, F1 99.06%, ROC-AUC 99.97%.
- 5-fold CV on train: **96.70% ± 0.70%** — the highest mean and the lowest spread of all models 
- Confusion matrix [[71, 1], [0, 42]] → malignant recall **100.00%**.
- Train accuracy 98.24% vs CV 96.70% → small gap, no overfitting.

**Why it fits this dataset:** after Z-score scaling the two classes are almost linearly separable (PC1 + PC2 alone explain 63.0% of the variance and already separate the classes). The RBF-kernel SVM finds the maximum-margin boundary, uses all features together, is robust to the remaining correlated features, and the margin makes it stable on a small dataset (455 training rows). Logistic Regression and Random Forest follow closely; Naive Bayes is last because its independence assumption is violated by strongly correlated features (radius/perimeter/area).

## 3. Per-model details

### KNN (core)

Accuracy 97.37% | Precision 96.67% | Recall 97.92% | F1 97.21% | CV 96.26% ± 1.49% | folds [95.604396, 95.604396, 96.703297, 94.505495, 98.901099]

```text
               precision    recall  f1-score   support

   Benign (B)     1.0000    0.9583    0.9787        72
Malignant (M)     0.9333    1.0000    0.9655        42

     accuracy                         0.9737       114
    macro avg     0.9667    0.9792    0.9721       114
 weighted avg     0.9754    0.9737    0.9739       114
```

![KNN confusion matrix](../outputs/charts/15_confusion_matrix_knn.png)

- Doctor's rule: K = round(√N_train) = round(√455) → **K = 21** (odd). Test accuracy 99.12%, CV 94.73%.
- Bonus tuning (K = 1…41, odd, 5-fold CV on train only): **best K = 3** (CV 96.26%). We choose K by CV, never by the test set; the test curve is shown only for illustration (one patient = 0.88% on a 114-patient test set).

![KNN K](../outputs/charts/13_knn_optimal_k.png)

### Naive Bayes (core)

Accuracy 93.86% | Precision 93.00% | Recall 94.15% | F1 93.49% | CV 91.87% ± 2.47% | folds [92.307692, 94.505495, 89.010989, 89.010989, 94.505495]

```text
               precision    recall  f1-score   support

   Benign (B)     0.9710    0.9306    0.9504        72
Malignant (M)     0.8889    0.9524    0.9195        42

     accuracy                         0.9386       114
    macro avg     0.9300    0.9415    0.9349       114
 weighted avg     0.9408    0.9386    0.9390       114
```

![Naive Bayes confusion matrix](../outputs/charts/15_confusion_matrix_naive_bayes.png)

### Decision Tree (core)

Accuracy 96.49% | Precision 97.37% | Recall 95.24% | F1 96.15% | CV 94.51% ± 2.20% | folds [97.802198, 91.208791, 94.505495, 93.406593, 95.604396]

```text
               precision    recall  f1-score   support

   Benign (B)     0.9474    1.0000    0.9730        72
Malignant (M)     1.0000    0.9048    0.9500        42

     accuracy                         0.9649       114
    macro avg     0.9737    0.9524    0.9615       114
 weighted avg     0.9668    0.9649    0.9645       114
```

![Decision Tree confusion matrix](../outputs/charts/15_confusion_matrix_decision_tree.png)

- GridSearchCV (criterion × max_depth × min_samples_leaf, 5-fold): criterion = `entropy`, max_depth = 3, min_samples_leaf = 3 (CV 94.51%).
- Tree: depth 3, 7 leaves — small, readable and pruned against overfitting.
- Feature importances: `concave_points_worst` 71.45%, `radius_worst` 20.74%, `texture_worst` 7.81%

![Tree](../outputs/charts/14_decision_tree_full.png)

![DT importance](../outputs/charts/15_feature_importance_dt.png)

### Random Forest (bonus)

Accuracy 98.25% | Precision 98.12% | Recall 98.12% | F1 98.12% | CV 94.95% ± 1.79% | folds [96.703297, 93.406593, 95.604396, 92.307692, 96.703297]

```text
               precision    recall  f1-score   support

   Benign (B)     0.9861    0.9861    0.9861        72
Malignant (M)     0.9762    0.9762    0.9762        42

     accuracy                         0.9825       114
    macro avg     0.9812    0.9812    0.9812       114
 weighted avg     0.9825    0.9825    0.9825       114
```

![Random Forest confusion matrix](../outputs/charts/15_confusion_matrix_random_forest.png)

- Top importances: `concave_points_worst` 16.56%, `concave_points_mean` 15.01%, `radius_worst` 14.59%, `concavity_worst` 7.93%, `concavity_mean` 6.09%
- Train accuracy 100.00% vs CV 94.95% → the forest memorises the training set, but averaging 300 trees keeps the test score high.

![RF importance](../outputs/charts/15b_feature_importance_rf.png)

### SVM (bonus)

Accuracy 99.12% | Precision 98.84% | Recall 99.31% | F1 99.06% | CV 96.70% ± 0.70% | folds [95.604396, 96.703297, 96.703297, 97.802198, 96.703297]

```text
               precision    recall  f1-score   support

   Benign (B)     1.0000    0.9861    0.9930        72
Malignant (M)     0.9767    1.0000    0.9882        42

     accuracy                         0.9912       114
    macro avg     0.9884    0.9931    0.9906       114
 weighted avg     0.9914    0.9912    0.9912       114
```

![SVM confusion matrix](../outputs/charts/15_confusion_matrix_svm.png)

### Logistic Regression (bonus)

Accuracy 98.25% | Precision 98.12% | Recall 98.12% | F1 98.12% | CV 96.26% ± 2.04% | folds [93.406593, 94.505495, 96.703297, 98.901099, 97.802198]

```text
               precision    recall  f1-score   support

   Benign (B)     0.9861    0.9861    0.9861        72
Malignant (M)     0.9762    0.9762    0.9762        42

     accuracy                         0.9825       114
    macro avg     0.9812    0.9812    0.9812       114
 weighted avg     0.9825    0.9825    0.9825       114
```

![Logistic Regression confusion matrix](../outputs/charts/15_confusion_matrix_logistic_regression.png)

## 4. 5-Fold Cross-Validation

![CV](../outputs/charts/18_cross_validation.png)

## 5. Impact of preprocessing (same split, same models)

*Before* = dirty data with only `NaN/inf → 0` and category codes (no imputation, no outlier handling, no scaling). *After* = full pipeline. *Original* = the clean Kaggle data with the same pipeline (reference).

| Model | Before % | After % | Gain | Original data % |
|---|---|---|---|---|
| KNN | 92.98 | 97.37 | +4.39 | 97.37 |
| Naive Bayes | 92.98 | 93.86 | +0.88 | 94.74 |
| Decision Tree | 94.74 | 96.49 | +1.75 | 95.61 |
| Random Forest | 96.49 | 98.25 | +1.75 | 98.25 |
| SVM | 91.23 | 99.12 | +7.89 | 99.12 |
| Logistic Regression | 93.86 | 98.25 | +4.39 | 99.12 |

![Before vs after](../outputs/charts/19_before_vs_after_preprocessing.png)

Distance-based models (KNN, SVM) and Logistic Regression gain the most because they need scaled, outlier-free inputs; tree models are scale-invariant and gain less. After cleaning, the scores are back at (or very close to) the scores on the original clean data → our cleaning recovered the information.

## 6. ROC curves

![ROC](../outputs/charts/20_roc_curves.png)

