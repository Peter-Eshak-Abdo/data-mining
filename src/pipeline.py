"""
pipeline.py
-----------
The project as a sequence of 7 steps. main.py runs them all; the Colab notebook
runs them one by one and displays the outputs between steps.

Every step receives and returns the same `state` dict.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from . import config as C
from . import data_loader as DL
from . import models as M
from . import preprocessing as P
from . import visualization as V

KEY_FEATURES = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean",
                "concave_points_mean", "smoothness_mean"]


def _log(state, msg):
    if state.get("verbose", True):
        print(msg)


def new_state(verbose: bool = True) -> dict:
    C.ensure_dirs()
    return {"verbose": verbose, "charts": {}, "results": {}}


# =============================================================================
def step_1_load_and_describe(state: dict) -> dict:
    raw, dirty, log = DL.build_datasets()
    numeric = DL.FEATURE_COLUMNS
    desc = P.describe_dataset(raw)
    stats = P.compute_statistics(raw, numeric)
    stats.round(4).to_csv(C.TABLES_DIR / "descriptive_statistics.csv")
    state.update(raw=raw, dirty=dirty, injection_log=log, numeric_cols=numeric,
                 categorical_cols=C.CATEGORICAL_COLS, stats=stats, description=desc)
    state["charts"]["target"] = V.plot_target_distribution(desc["target_counts"])
    state["charts"]["features"] = V.plot_feature_distributions(raw, KEY_FEATURES)
    _log(state, f"[1] Raw data from {log['source']}: {desc['rows']} rows x {desc['columns']} columns | "
                f"target {desc['target_counts']}")
    _log(state, f"    Dirty data saved: {log['rows_after_injection']} rows, "
                f"{log['total_missing_cells']} missing cells, {log['total_outliers_injected']} outliers injected")
    return state


# =============================================================================
def step_2_audit(state: dict) -> dict:
    dirty, numeric = state["dirty"], state["numeric_cols"]
    audit = P.audit_missing(dirty)
    n_dup = int(dirty.duplicated().sum())
    iqr_dirty = P.detect_outliers_iqr(dirty, numeric)
    z_dirty = P.detect_outliers_zscore(dirty, numeric)
    iqr_raw = P.detect_outliers_iqr(state["raw"], numeric)
    audit.to_csv(C.TABLES_DIR / "missing_audit.csv")
    iqr_dirty.round(4).to_csv(C.TABLES_DIR / "outliers_iqr_dirty.csv")
    state.update(audit=audit, n_duplicates=n_dup, iqr_dirty=iqr_dirty, z_dirty=z_dirty, iqr_raw=iqr_raw)
    state["charts"]["missing_heatmap"] = V.plot_missing_heatmap(dirty)
    state["charts"]["missing_bar"] = V.plot_missing_bar(audit)
    _log(state, f"[2] Audit: {int(audit.missing_count.sum())} NaN, {int(audit.inf_count.sum())} inf, "
                f"{n_dup} duplicates, {int(iqr_dirty.n_outliers.sum())} IQR-outliers "
                f"({int(z_dirty.sum())} by |z|>3)")
    return state


# =============================================================================
def step_3_clean(state: dict) -> dict:
    dirty, raw, numeric, cat = state["dirty"], state["raw"], state["numeric_cols"], state["categorical_cols"]
    cleaned, report = P.clean_full_dataset(dirty, numeric, cat)

    # ---- Noise: binning on the noisy column. We know the true values (raw), so we can measure it.
    dedup = dirty.drop_duplicates().reset_index(drop=True)
    truth = dedup[[C.ID_COL]].merge(raw[[C.ID_COL, C.NOISE_COLUMN]], on=C.ID_COL, how="left")[C.NOISE_COLUMN]
    noisy = cleaned[C.NOISE_COLUMN]
    base_mae = float(np.mean(np.abs(noisy - truth)))
    trials = []
    for size in (3, 5, 7, 10):
        for method in ("mean", "median", "boundary"):
            sm = P.smooth_column(noisy, size, method)
            trials.append({"bin_size": size, "method": method, "mae": float(np.mean(np.abs(sm - truth)))})
    trials = pd.DataFrame(trials).sort_values("mae")
    best = trials.iloc[0]
    noise_info = {"column": C.NOISE_COLUMN, "mae_noisy_vs_true": base_mae,
                  "best_bin_size": int(best.bin_size), "best_method": best.method,
                  "mae_smoothed_vs_true": float(best.mae),
                  "noise_reduction_percent": float((base_mae - best.mae) / base_mae * 100),
                  "trials": trials.round(5).to_dict(orient="records")}
    if best.mae < base_mae:
        cleaned[C.NOISE_COLUMN] = P.smooth_column(noisy, int(best.bin_size), best.method)
    noise_info["applied"] = bool(best.mae < base_mae)

    demo = P.binning_demo(dirty)
    vals = np.array([float(v) for v in demo[demo.Method == "Original (sorted)"].Values.str.cat(sep=", ").split(", ")])
    smoothed = {m: np.array([float(v) for v in demo[demo.Method == m].Values.str.cat(sep=", ").split(", ")])
                for m in ["By Bin Mean", "By Bin Median", "By Bin Boundary"]}
    demo.to_csv(C.TABLES_DIR / "binning_demo.csv", index=False)

    cleaned.to_csv(C.CLEANED_PATH, index=False)
    iqr_after = P.detect_outliers_iqr(cleaned, numeric)
    state.update(cleaned=cleaned, clean_report=report, noise_info=noise_info, binning_demo=demo,
                 iqr_after=iqr_after)
    state["charts"].update({f"box_{k}": v for k, v in V.plot_boxplots(dirty, cleaned, C.OUTLIER_COLUMNS).items()})
    state["charts"]["binning"] = V.plot_binning(vals, smoothed, C.BINNING_DEMO_BINS)
    _log(state, f"[3] Cleaning: {report['duplicates_removed']} duplicates removed, {report['inf_replaced']} inf "
                f"-> NaN, {report['negative_invalid_total']} impossible negatives -> NaN, {report['missing_before']} missing -> {report['missing_after']}, "
                f"{report['outliers_capped']} values capped (IQR).")
    _log(state, f"    Noise: MAE {base_mae:.4f} -> {best.mae:.4f} with bin size {int(best.bin_size)} "
                f"({best.method}) = {noise_info['noise_reduction_percent']:.1f}% less noise")
    return state


# =============================================================================
def step_4_transform_and_split(state: dict) -> dict:
    cleaned, dirty, numeric, cat = state["cleaned"], state["dirty"], state["numeric_cols"], state["categorical_cols"]

    # ---- Normalization comparison (section formulas)
    norm = P.normalization_comparison(cleaned, ["area_mean", "radius_mean", "smoothness_mean"])
    norm["summary"].to_csv(C.TABLES_DIR / "normalization_summary.csv")
    norm["samples"].round(5).to_csv(C.TABLES_DIR / "normalization_samples.csv", index=False)
    s = cleaned["area_mean"]
    ds, j = P.decimal_scaling(s)
    state["charts"]["normalization"] = V.plot_normalization(s, P.min_max_normalize(s), P.z_score_normalize(s), ds, j)

    # ---- Correlation
    corr = P.correlation_analysis(cleaned, numeric)
    state["charts"]["correlation"] = V.plot_correlation_heatmap(corr["matrix"])

    # ---- Train / Test split on the (deduplicated) DIRTY data -> all learned cleaning happens on train only
    data = dirty.drop_duplicates().reset_index(drop=True)
    X = data.drop(columns=[C.TARGET])
    y_raw = data[C.TARGET]
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_raw, test_size=C.TEST_SIZE, stratify=y_raw, random_state=C.RANDOM_STATE)
    le = LabelEncoder().fit(y_train_raw)                       # fit on TRAIN only
    y_train, y_test = le.transform(y_train_raw), le.transform(y_test_raw)
    class_names = ["Benign (B)" if c == "B" else "Malignant (M)" for c in le.classes_]

    prep = P.build_preprocessor(numeric, cat, scaler="standard", corr_filter=True)
    prep.fit(X_train, y_train)
    kept = list(prep.get_feature_names_out())
    num_kept = [f for f in kept if f in numeric]
    dropped = [f for f in numeric if f not in num_kept]

    # ---- PCA (on all scaled numeric features, train only)
    prep_nocorr = P.build_preprocessor(numeric, [], scaler="standard", corr_filter=False).fit(X_train)
    Xtr_scaled = prep_nocorr.transform(X_train)
    pca = P.pca_analysis(Xtr_scaled)
    state["charts"]["pca"] = V.plot_pca_variance(pca["explained_ratio"], pca["cumulative"], pca["n_components_95"])
    X2 = PCA(n_components=2, random_state=C.RANDOM_STATE).fit_transform(Xtr_scaled)
    state["charts"]["pca_scatter"] = V.plot_pca_scatter(X2, y_train, class_names, (pca["pc1"], pca["pc2"]))

    # ---- Distances (on scaled training data)
    dist = P.distance_demo(Xtr_scaled, y_train, np.asarray(le.classes_))
    dist["table"].round(4).to_csv(C.TABLES_DIR / "distance_demo.csv")

    state.update(norm=norm, decimal_j_area=j, corr=corr, X_train=X_train, X_test=X_test, y_train=y_train,
                 y_test=y_test, label_encoder=le, class_names=class_names, preprocessor=prep,
                 kept_features=kept, dropped_features=dropped, pca=pca, distances=dist,
                 prep_nocorr=prep_nocorr, split_ids={"train": X_train[C.ID_COL].tolist(),
                                                     "test": X_test[C.ID_COL].tolist()})
    _log(state, f"[4] Split: train {len(X_train)} / test {len(X_test)} (stratified). "
                f"Correlation filter dropped {len(dropped)} redundant features -> {len(kept)} model features.")
    _log(state, f"    PCA: {pca['n_components_95']} of {pca['n_features']} components keep "
                f"{pca['cumulative'][pca['n_components_95'] - 1] * 100:.2f}% of the variance.")
    return state


# =============================================================================
def step_5_models(state: dict) -> dict:
    prep, Xtr, Xte, ytr, yte = (state[k] for k in ("preprocessor", "X_train", "X_test", "y_train", "y_test"))
    cn = state["class_names"]
    k_sqrt = M.sqrt_k(len(Xtr))
    knn_tune = M.tune_knn(prep, Xtr, ytr, Xte, yte)
    dt_params = M.tune_decision_tree(prep, Xtr, ytr)
    models = M.build_models(len(Xtr), knn_tune["best_k"], dt_params)
    results = M.run_all_models(prep, models, Xtr, ytr, Xte, yte, cn)

    # KNN with the doctor's sqrt(N) rule (for comparison with the tuned K)
    knn_sqrt = M.evaluate_pipeline("KNN (sqrt N)", Pipeline([("prep", prep), ("clf", KNeighborsClassifier(k_sqrt))]),
                                   Xtr, ytr, Xte, yte, cn)
    # PCA + KNN (bonus: fewer dimensions, same accuracy?)
    n95 = state["pca"]["n_components_95"]
    knn_pca = M.evaluate_pipeline(
        "KNN + PCA", Pipeline([("prep", state["prep_nocorr"]), ("pca", PCA(n_components=n95, random_state=C.RANDOM_STATE)),
                               ("clf", KNeighborsClassifier(knn_tune["best_k"]))]), Xtr, ytr, Xte, yte, cn)

    table = M.comparison_table(results)
    best = M.pick_best(table)
    table.round(4).to_csv(C.TABLES_DIR / "model_comparison.csv")

    ch = state["charts"]
    ch["knn_k"] = V.plot_knn_k(knn_tune, k_sqrt)
    dt_pipe = results["Decision Tree"]["pipeline"]
    feat_names = dt_pipe.named_steps["prep"].get_feature_names_out()
    ch["tree"] = V.plot_decision_tree(dt_pipe.named_steps["clf"], feat_names, ["Benign", "Malignant"])
    ch["dt_importance"] = V.plot_feature_importance(dt_pipe.named_steps["clf"].feature_importances_, feat_names,
                                                    "Decision Tree — feature importance", "15_feature_importance_dt")
    rf_pipe = results["Random Forest"]["pipeline"]
    ch["rf_importance"] = V.plot_feature_importance(rf_pipe.named_steps["clf"].feature_importances_, feat_names,
                                                    "Random Forest — feature importance (top 15)",
                                                    "15b_feature_importance_rf")
    for n in M.MODEL_ORDER:
        slug = n.lower().replace(" ", "_")
        ch[f"cm_{slug}"] = V.plot_confusion_matrix(results[n]["confusion_matrix"], ["Benign", "Malignant"],
                                                   f"{n} — Accuracy {results[n]['accuracy']:.2f}%",
                                                   f"15_confusion_matrix_{slug}")
    ch["cm_all"] = V.plot_confusion_grid(results, M.MODEL_ORDER, ["Benign", "Malignant"])
    ch["comparison"] = V.plot_model_comparison(table, best)
    ch["cv"] = V.plot_cv_scores(results, M.MODEL_ORDER)
    ch["roc"] = V.plot_roc_curves(results, M.MODEL_ORDER)

    dt_imp = pd.Series(dt_pipe.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
    rf_imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
    state.update(k_sqrt=k_sqrt, knn_tune=knn_tune, dt_params=dt_params, models=models, model_results=results,
                 knn_sqrt=knn_sqrt, knn_pca=knn_pca, table=table, best_model=best, dt_importance=dt_imp,
                 rf_importance=rf_imp, tree_depth=int(dt_pipe.named_steps["clf"].get_depth()),
                 tree_leaves=int(dt_pipe.named_steps["clf"].get_n_leaves()))
    for n in M.MODEL_ORDER:
        r = results[n]
        _log(state, f"[5] {n:<20} Acc {r['accuracy']:6.2f}% | P {r['precision']:6.2f}% | R {r['recall']:6.2f}% | "
                    f"F1 {r['f1']:6.2f}% | CV {r['cv_mean']:.2f}±{r['cv_std']:.2f}")
    _log(state, f"    Best model: {best}")
    return state


# =============================================================================
def step_6_before_after(state: dict) -> dict:
    dirty, raw = state["dirty"], state["raw"]
    numeric, cat = state["numeric_cols"], state["categorical_cols"]
    data = dirty.drop_duplicates().reset_index(drop=True).set_index(C.ID_COL)
    tr_ids, te_ids = state["split_ids"]["train"], state["split_ids"]["test"]
    Xb = M.naive_matrix(data, numeric, cat)
    before = M.before_after_scores(state["models"], Xb.loc[tr_ids], Xb.loc[te_ids], state["y_train"], state["y_test"])
    after = {n: state["model_results"][n]["accuracy"] for n in M.MODEL_ORDER}

    # Reference: the original Kaggle data (no injected problems) with the same split + same pipeline
    r = DL.add_size_category(raw).set_index(C.ID_COL)
    ref_prep = P.build_preprocessor(numeric, cat)
    ref = {}
    from sklearn.base import clone
    for n in M.MODEL_ORDER:
        pipe = Pipeline([("prep", clone(ref_prep)), ("clf", clone(state["models"][n]))])
        pipe.fit(r.loc[tr_ids].drop(columns=[C.TARGET]), state["y_train"])
        ref[n] = pipe.score(r.loc[te_ids].drop(columns=[C.TARGET]), state["y_test"]) * 100
    state.update(before_scores=before, after_scores=after, original_scores=ref)
    state["charts"]["before_after"] = V.plot_before_after(before, after, M.MODEL_ORDER)
    for n in M.MODEL_ORDER:
        _log(state, f"[6] {n:<20} before {before[n]:6.2f}%  ->  after {after[n]:6.2f}%  "
                    f"(original data {ref[n]:6.2f}%)")
    return state


# =============================================================================
def _f(x, nd=6):
    return None if x is None else round(float(x), nd)


def step_7_save(state: dict) -> dict:
    res = state["model_results"]
    stats_cols = ["radius_mean", "texture_mean", "area_mean", "smoothness_mean", "concave_points_mean"]
    summary = {
        "generated_on": str(date.today()),
        "dataset": {"name": C.DATASET_NAME, "kaggle": C.KAGGLE_URL, "source_used": state["injection_log"]["source"],
                    **state["description"], "n_features_original": len(state["numeric_cols"])},
        "statistics_selected": {c: {k: _f(v) for k, v in state["stats"].loc[c].items()} for c in stats_cols},
        "injection": state["injection_log"],
        "audit": {"missing_total": int(state["audit"].missing_count.sum()),
                  "inf_total": int(state["audit"].inf_count.sum()),
                  "missing_per_column": {k: int(v) for k, v in state["audit"].missing_count.items() if v > 0},
                  "duplicates": state["n_duplicates"],
                  "iqr_outliers_dirty_total": int(state["iqr_dirty"].n_outliers.sum()),
                  "iqr_outliers_dirty_injected_cols": {c: int(state["iqr_dirty"].loc[c, "n_outliers"])
                                                       for c in C.OUTLIER_COLUMNS},
                  "iqr_outliers_raw_total": int(state["iqr_raw"].n_outliers.sum()),
                  "zscore_outliers_dirty_total": int(state["z_dirty"].sum()),
                  "iqr_bounds_dirty": {c: {k: _f(v) for k, v in state["iqr_dirty"].loc[c, ["Q1", "Q3", "IQR", "Lower", "Upper"]].items()}
                                       for c in C.OUTLIER_COLUMNS}},
        "cleaning": {**{k: v for k, v in state["clean_report"].items() if k != "mean_vs_median"},
                     "mean_vs_median": {c: {k: _f(v) for k, v in d.items()} for c, d in state["clean_report"]["mean_vs_median"].items()},
                     "iqr_outliers_after_total": int(state["iqr_after"].n_outliers.sum()),
                     "cleaned_shape": list(state["cleaned"].shape)},
        "noise": {k: (_f(v) if isinstance(v, float) else v) for k, v in state["noise_info"].items() if k != "trials"},
        "binning_demo": state["binning_demo"].to_dict(orient="records"),
        "normalization": {"area_mean_decimal_j": state["decimal_j_area"],
                          "summary": state["norm"]["summary"].reset_index().to_dict(orient="records")},
        "correlation": {"threshold": C.CORR_THRESHOLD,
                        "redundant_pairs_count": len(state["corr"]["redundant_pairs"]),
                        "top_pairs": [list(p) for p in state["corr"]["redundant_pairs"][:10]],
                        "dropped_features": state["dropped_features"],
                        "n_model_features": len(state["kept_features"]),
                        "model_features": state["kept_features"]},
        "pca": {"n_features": state["pca"]["n_features"], "n_components_95": state["pca"]["n_components_95"],
                "variance_at_n95": _f(state["pca"]["cumulative"][state["pca"]["n_components_95"] - 1] * 100),
                "pc1_percent": _f(state["pca"]["pc1"] * 100), "pc2_percent": _f(state["pca"]["pc2"] * 100),
                "pc1_pc2_percent": _f((state["pca"]["pc1"] + state["pca"]["pc2"]) * 100)},
        "distances": {"query_class": state["distances"]["query_class"],
                      "table": {k: {m: _f(v) for m, v in d.items()} for k, d in state["distances"]["table"].to_dict(orient="index").items()}},
        "split": {"train": len(state["X_train"]), "test": len(state["X_test"]), "test_size": C.TEST_SIZE,
                  "train_class_counts": {str(state["label_encoder"].classes_[k]): int(v) for k, v in zip(*np.unique(state["y_train"], return_counts=True))},
                  "test_class_counts": {str(state["label_encoder"].classes_[k]): int(v) for k, v in zip(*np.unique(state["y_test"], return_counts=True))},
                  "label_mapping": {str(c): int(i) for i, c in enumerate(state["label_encoder"].classes_)}},
        "knn": {"k_sqrt_rule": state["k_sqrt"], "best_k_cv": state["knn_tune"]["best_k"],
                "best_k_cv_accuracy": _f(state["knn_tune"]["best_cv_accuracy"] * 100),
                "sqrt_rule_test_accuracy": _f(state["knn_sqrt"]["accuracy"]),
                "sqrt_rule_cv_mean": _f(state["knn_sqrt"]["cv_mean"]),
                "pca_knn_accuracy": _f(state["knn_pca"]["accuracy"]),
                "pca_knn_cv_mean": _f(state["knn_pca"]["cv_mean"]),
                "curve": {"k": state["knn_tune"]["k_values"],
                          "cv_accuracy": [_f(v * 100) for v in state["knn_tune"]["cv_accuracy"]],
                          "test_accuracy": [_f(v * 100) for v in state["knn_tune"]["test_accuracy"]]}},
        "decision_tree": {**{k: (v if not isinstance(v, float) else _f(v * 100)) for k, v in state["dt_params"].items()},
                          "depth": state["tree_depth"], "leaves": state["tree_leaves"],
                          "importance_top": {k: _f(v * 100) for k, v in state["dt_importance"][state["dt_importance"] > 0].head(10).items()}},
        "random_forest": {"importance_top": {k: _f(v * 100) for k, v in state["rf_importance"].head(10).items()}},
        "models": {n: {"type": "Core" if n in M.CORE_MODELS else "Bonus",
                       "accuracy": _f(r["accuracy"]), "precision_macro": _f(r["precision"]),
                       "recall_macro": _f(r["recall"]), "f1_macro": _f(r["f1"]),
                       "malignant_recall": _f(r["malignant_recall"]), "roc_auc": _f(r["roc_auc"]),
                       "train_accuracy": _f(r["train_accuracy"]),
                       "cv_scores": [_f(v) for v in r["cv_scores"]], "cv_mean": _f(r["cv_mean"]), "cv_std": _f(r["cv_std"]),
                       "confusion_matrix": r["confusion_matrix"].tolist(),
                       "classification_report": r["report_text"]}
                   for n, r in res.items()},
        "best_model": state["best_model"],
        "before_after": {n: {"before": _f(state["before_scores"][n]), "after": _f(state["after_scores"][n]),
                             "original_data": _f(state["original_scores"][n]),
                             "gain": _f(state["after_scores"][n] - state["before_scores"][n])} for n in M.MODEL_ORDER},
        "charts": {k: f"outputs/charts/{v.split('/')[-1]}" for k, v in state["charts"].items()},
    }
    with open(C.RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    state["summary"] = summary
    from . import reporting
    reporting.write_reports(summary, state)
    _log(state, f"[7] Saved {C.RESULTS_PATH.relative_to(C.ROOT_DIR)} + {len(state['charts'])} charts + reports in docs/")
    return state


STEPS = [step_1_load_and_describe, step_2_audit, step_3_clean, step_4_transform_and_split,
         step_5_models, step_6_before_after, step_7_save]


def run_all(verbose: bool = True) -> dict:
    state = new_state(verbose)
    for step in STEPS:
        state = step(state)
    return state
