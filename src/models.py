"""
models.py
---------
Training + evaluation of the classifiers.

Core (from the course / doctor's code):
    1. K-Nearest Neighbors  -> K = round(sqrt(N_train))  + bonus tuning of K (5-fold CV)
    2. Gaussian Naive Bayes
    3. Decision Tree        -> full tree plot + feature importances
Bonus:
    4. Random Forest
    5. Support Vector Machine (RBF)
    6. Logistic Regression

Every model is wrapped in a Pipeline(preprocessor -> classifier) so cross-validation
re-fits the preprocessing inside every fold (no data leakage).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C

MODEL_ORDER = ["KNN", "Naive Bayes", "Decision Tree", "Random Forest", "SVM", "Logistic Regression"]
CORE_MODELS = MODEL_ORDER[:3]
BONUS_MODELS = MODEL_ORDER[3:]


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)


def sqrt_k(n_train: int) -> int:
    """Doctor's rule: K = round(sqrt(N)); make it odd to avoid ties in binary voting."""
    k = int(round(math.sqrt(n_train)))
    return k if k % 2 == 1 else k + 1


# -----------------------------------------------------------------------------
# Hyper-parameter tuning (on TRAIN only, with CV)
# -----------------------------------------------------------------------------
def tune_knn(preprocessor, X_train, y_train, X_test, y_test, k_values=range(1, 42, 2)) -> dict:
    cv_scores, test_scores = [], []
    for k in k_values:
        pipe = Pipeline([("prep", clone(preprocessor)), ("clf", KNeighborsClassifier(n_neighbors=k))])
        cv_scores.append(cross_val_score(pipe, X_train, y_train, cv=cv_splitter(), scoring="accuracy").mean())
        test_scores.append(pipe.fit(X_train, y_train).score(X_test, y_test))
    k_values = list(k_values)
    best_idx = int(np.argmax(cv_scores))          # chosen by CV, not by test score
    return {"k_values": k_values, "cv_accuracy": cv_scores, "test_accuracy": test_scores,
            "best_k": k_values[best_idx], "best_cv_accuracy": float(cv_scores[best_idx])}


def tune_decision_tree(preprocessor, X_train, y_train) -> dict:
    pipe = Pipeline([("prep", clone(preprocessor)),
                     ("clf", DecisionTreeClassifier(random_state=C.RANDOM_STATE))])
    grid = {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [3, 4, 5, 6, None],
            "clf__min_samples_leaf": [1, 3, 5]}
    gs = GridSearchCV(pipe, grid, cv=cv_splitter(), scoring="accuracy").fit(X_train, y_train)
    p = gs.best_params_
    return {"criterion": p["clf__criterion"], "max_depth": p["clf__max_depth"],
            "min_samples_leaf": p["clf__min_samples_leaf"], "best_cv_accuracy": float(gs.best_score_)}


def build_models(n_train: int, best_k: int, dt_params: dict) -> dict:
    return {
        "KNN": KNeighborsClassifier(n_neighbors=best_k),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(criterion=dt_params["criterion"], max_depth=dt_params["max_depth"],
                                                min_samples_leaf=dt_params["min_samples_leaf"],
                                                random_state=C.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=C.RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=C.RANDOM_STATE),
    }


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def _scores(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def evaluate_pipeline(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test,
                      class_names: list[str]) -> dict:
    cv = cross_val_score(clone(pipe), X_train, y_train, cv=cv_splitter(), scoring="accuracy")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    scores = _scores(pipe, X_test)
    fpr, tpr, _ = roc_curve(y_test, scores)
    return {
        "name": name,
        "pipeline": pipe,
        "accuracy": accuracy_score(y_test, y_pred) * 100,
        "precision": precision_score(y_test, y_pred, average="macro") * 100,
        "recall": recall_score(y_test, y_pred, average="macro") * 100,
        "f1": f1_score(y_test, y_pred, average="macro") * 100,
        "malignant_recall": recall_score(y_test, y_pred, pos_label=1) * 100,
        "train_accuracy": pipe.score(X_train, y_train) * 100,
        "cv_scores": (cv * 100).tolist(),
        "cv_mean": cv.mean() * 100,
        "cv_std": cv.std() * 100,
        "roc_auc": roc_auc_score(y_test, scores) * 100,
        "roc_curve": (fpr, tpr),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report_text": classification_report(y_test, y_pred, target_names=class_names, digits=4),
        "report_dict": classification_report(y_test, y_pred, target_names=class_names, output_dict=True),
        "y_pred": y_pred,
    }


def run_all_models(preprocessor, models: dict, X_train, y_train, X_test, y_test, class_names) -> dict:
    results = {}
    for name in MODEL_ORDER:
        pipe = Pipeline([("prep", clone(preprocessor)), ("clf", models[name])])
        results[name] = evaluate_pipeline(name, pipe, X_train, y_train, X_test, y_test, class_names)
    return results


def comparison_table(results: dict) -> pd.DataFrame:
    rows = []
    for name in MODEL_ORDER:
        r = results[name]
        rows.append({"Model": name, "Type": "Core" if name in CORE_MODELS else "Bonus",
                     "Accuracy %": r["accuracy"], "Precision %": r["precision"],
                     "Recall %": r["recall"], "F1 %": r["f1"],
                     "Malignant Recall %": r["malignant_recall"], "ROC-AUC %": r["roc_auc"],
                     "CV Mean %": r["cv_mean"], "CV Std %": r["cv_std"],
                     "Train Acc %": r["train_accuracy"]})
    return pd.DataFrame(rows).set_index("Model")


def pick_best(table: pd.DataFrame) -> str:
    """Highest test F1; ties -> higher CV mean -> lower CV std."""
    t = table.round(4).sort_values(["F1 %", "Accuracy %", "CV Mean %", "CV Std %"],
                                   ascending=[False, False, False, True])
    return t.index[0]


# -----------------------------------------------------------------------------
# Impact of preprocessing (Before vs After)
# -----------------------------------------------------------------------------
def naive_matrix(df: pd.DataFrame, numeric_cols, categorical_cols) -> pd.DataFrame:
    """'Before preprocessing': only what is needed to make the code run
    (inf/NaN -> 0, categories -> integer codes). No imputation, no outlier
    handling, no scaling."""
    X = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0).copy()
    for c in categorical_cols:
        X[c] = df[c].astype("category").cat.codes  # NaN -> -1
    return X


def before_after_scores(models: dict, Xb_train, Xb_test, y_train, y_test) -> dict:
    out = {}
    for name in MODEL_ORDER:
        clf = clone(models[name]).fit(Xb_train, y_train)
        out[name] = accuracy_score(y_test, clf.predict(Xb_test)) * 100
    return out
