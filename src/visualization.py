"""
visualization.py
----------------
Every chart of the project. All figures are saved as PNG, 300 DPI, on a clean
white background (print-friendly for the capsule file) into outputs/charts/.
Each function returns the saved file path.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

from . import config as C  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#555555"
GRID = "#E3E3E3"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": C.NAVY,
        "axes.labelsize": 11, "axes.labelcolor": TEXT, "axes.edgecolor": "#B0B0B0",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
    })


setup_style()


def save(fig, name: str) -> str:
    C.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=C.DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


# -----------------------------------------------------------------------------
# EDA
# -----------------------------------------------------------------------------
def plot_target_distribution(counts: dict) -> str:
    labels = {"B": "Benign (B)", "M": "Malignant (M)"}
    keys = ["B", "M"]
    vals = [counts[k] for k in keys]
    total = sum(vals)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar([labels[k] for k in keys], vals, color=[C.CLASS_COLORS[k] for k in keys],
                  width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + total * 0.01, f"{v}  ({v / total:.1%})",
                ha="center", va="bottom", fontsize=12, color=TEXT, fontweight="bold")
    ax.set_ylabel("Number of patients")
    ax.set_title("Target distribution — diagnosis")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="x", visible=False)
    return save(fig, "01_target_distribution")


def plot_feature_distributions(df: pd.DataFrame, cols: list[str]) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, col in zip(axes.ravel(), cols):
        for cls in ["B", "M"]:
            ax.hist(df.loc[df[C.TARGET] == cls, col], bins=30, alpha=0.65, color=C.CLASS_COLORS[cls],
                    label="Benign" if cls == "B" else "Malignant", edgecolor="white", linewidth=0.5)
        ax.set_title(col, fontsize=12)
        ax.set_ylabel("Count")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Feature distributions by diagnosis (original data)", fontsize=15,
                 fontweight="bold", color=C.NAVY)
    fig.tight_layout()
    return save(fig, "02_feature_distributions")


# -----------------------------------------------------------------------------
# Data audit
# -----------------------------------------------------------------------------
def plot_missing_heatmap(dirty: pd.DataFrame) -> str:
    num = dirty.select_dtypes(include=np.number)
    mask = dirty.isna().astype(float)
    for c in num.columns:
        mask.loc[np.isinf(num[c]), c] = 2.0          # mark inf separately
    cols = [c for c in mask.columns if mask[c].sum() > 0]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    cmap = matplotlib.colors.ListedColormap(["#F4F6F8", C.ORANGE, C.NAVY])
    ax.imshow(mask[cols].T.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    ax.set_xlabel("Row index (dirty dataset)")
    ax.grid(False)
    ax.set_title("Missing values heatmap — dirty dataset (orange = NaN, navy = ±inf)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C.ORANGE, label="Missing (NaN)"), Patch(color=C.NAVY, label="±inf")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    return save(fig, "03_missing_values_heatmap")


def plot_missing_bar(audit: pd.DataFrame) -> str:
    a = audit.copy()
    a["total"] = a["missing_count"] + a["inf_count"]
    a = a.sort_values("total")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(a.index, a["missing_count"], color=C.ORANGE, label="NaN", height=0.6)
    ax.barh(a.index, a["inf_count"], left=a["missing_count"], color=C.NAVY, label="±inf", height=0.6)
    for i, (m, inf) in enumerate(zip(a["missing_count"], a["inf_count"])):
        ax.text(m + inf + 0.4, i, f"{int(m + inf)}", va="center", fontsize=10, color=TEXT)
    ax.set_xlabel("Number of problematic cells")
    ax.set_title("Missing / infinite values per column (before cleaning)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, "04_missing_values_bar")


def _boxgrid(frames: dict, cols: list[str], title: str, name: str) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = [C.ORANGE, C.BLUE]
    for ax, col in zip(axes.ravel(), cols):
        data = [f[col].replace([np.inf, -np.inf], np.nan).dropna() for f in frames.values()]
        bp = ax.boxplot(data, tick_labels=list(frames.keys()), patch_artist=True, widths=0.5,
                        flierprops=dict(marker="o", markersize=4, markerfacecolor=C.RED, alpha=0.6,
                                        markeredgecolor="none"),
                        medianprops=dict(color=TEXT, linewidth=1.6))
        for patch, color in zip(bp["boxes"], colors[-len(data):] if len(data) == 1 else colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.set_title(col, fontsize=12)
        ax.grid(axis="x", visible=False)
    fig.suptitle(title, fontsize=15, fontweight="bold", color=C.NAVY)
    fig.tight_layout()
    return save(fig, name)


def plot_boxplots(dirty: pd.DataFrame, cleaned: pd.DataFrame, cols: list[str]) -> dict:
    return {
        "before": _boxgrid({"Before": dirty}, cols, "Boxplots BEFORE cleaning (injected outliers visible)",
                           "05_boxplots_before"),
        "after": _boxgrid({"After": cleaned}, cols, "Boxplots AFTER IQR capping", "06_boxplots_after"),
        "both": _boxgrid({"Before": dirty, "After": cleaned}, cols,
                         "Outlier handling with the IQR rule — before vs after", "07_boxplots_before_vs_after"),
    }


# -----------------------------------------------------------------------------
# Binning & normalization
# -----------------------------------------------------------------------------
def plot_binning(demo_values: np.ndarray, smoothed: dict, n_bins: int) -> str:
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(1, len(demo_values) + 1)
    ax.plot(x, demo_values, "o-", color=C.GRAY, lw=2, ms=9, label="Original (sorted)")
    markers = {"By Bin Mean": ("s", C.BLUE), "By Bin Median": ("D", C.ORANGE), "By Bin Boundary": ("^", C.GREEN)}
    for name, vals in smoothed.items():
        m, col = markers[name]
        ax.plot(x, vals, m, linestyle="--", color=col, lw=2, ms=9, label=name, alpha=0.9)
    size = len(demo_values) // n_bins
    for b in range(1, n_bins):
        ax.axvline(b * size + 0.5, color="#999999", ls=":", lw=1.5)
    for b in range(n_bins):
        ax.text(b * size + size / 2 + 0.5, ax.get_ylim()[1], f"Bin {b + 1}", ha="center", va="bottom",
                color=C.NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xlabel("Value position (sorted)")
    ax.set_ylabel(C.BINNING_COLUMN)
    ax.set_title(f"Noise smoothing by equal-frequency binning ({n_bins} bins)", pad=24)
    ax.legend(loc="upper left", ncol=2)
    return save(fig, "08_binning_smoothing")


def plot_normalization(series: pd.Series, mm, zs, ds, j: int) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    data = [(series, "Original", C.GRAY), (mm, "Min-Max [0, 1]", C.BLUE),
            (zs, "Z-Score (mean 0, std 1)", C.ORANGE), (ds, f"Decimal scaling (j = {j})", C.GREEN)]
    for ax, (s, title, col) in zip(axes, data):
        ax.hist(s, bins=30, color=col, alpha=0.8, edgecolor="white")
        ax.set_title(title, fontsize=12)
        ax.text(0.97, 0.95, f"min {s.min():.3g}\nmax {s.max():.3g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9.5, color=TEXT,
                bbox=dict(facecolor="white", edgecolor=GRID))
    fig.suptitle(f"Normalization methods applied to '{series.name}' — same shape, different scale",
                 fontsize=14, fontweight="bold", color=C.NAVY)
    fig.tight_layout()
    return save(fig, "09_normalization_comparison")


# -----------------------------------------------------------------------------
# Correlation & PCA
# -----------------------------------------------------------------------------
def plot_correlation_heatmap(corr: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(15, 12.5))
    sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, ax=ax,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"}, linewidths=0.3, linecolor="white")
    ax.set_title("Correlation matrix — numeric features (cleaned data)", fontsize=16)
    ax.tick_params(labelsize=9)
    return save(fig, "10_correlation_heatmap")


def plot_pca_variance(ratio, cumulative, n95: int) -> str:
    k = len(ratio)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(1, k + 1)
    ax.bar(x, ratio * 100, color=C.BLUE, alpha=0.85, label="Individual explained variance")
    ax.plot(x, cumulative * 100, "o-", color=C.ORANGE, lw=2, ms=5, label="Cumulative explained variance")
    ax.axhline(C.PCA_VARIANCE_TARGET * 100, color=C.GREEN, ls="--", lw=1.6)
    ax.axvline(n95, color=C.GREEN, ls="--", lw=1.6)
    ax.annotate(f"{n95} components ⇒ {cumulative[n95 - 1] * 100:.1f}% variance",
                xy=(n95, cumulative[n95 - 1] * 100), xytext=(n95 + 2, 70),
                arrowprops=dict(arrowstyle="->", color=TEXT), fontsize=11, color=TEXT)
    ax.set_xticks(x)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_ylim(0, 105)
    ax.set_title("PCA — explained variance (fitted on training data)")
    ax.legend(loc="center right")
    return save(fig, "11_pca_explained_variance")


def plot_pca_scatter(X2: np.ndarray, y: np.ndarray, class_names: list[str], var2: tuple) -> str:
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        cls = "B" if name.startswith("B") else "M"
        ax.scatter(X2[y == i, 0], X2[y == i, 1], s=22, alpha=0.7, color=C.CLASS_COLORS[cls],
                   label=name, edgecolor="white", linewidth=0.4)
    ax.set_xlabel(f"PC1 ({var2[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var2[1] * 100:.1f}% variance)")
    ax.set_title("Training data projected on the first 2 principal components")
    ax.legend()
    return save(fig, "12_pca_2d_scatter")


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
def plot_knn_k(tune: dict, k_sqrt: int) -> str:
    fig, ax = plt.subplots(figsize=(11, 5))
    k = tune["k_values"]
    ax.plot(k, np.array(tune["cv_accuracy"]) * 100, "o-", color=C.BLUE, lw=2, ms=6, label="5-fold CV accuracy (train)")
    ax.plot(k, np.array(tune["test_accuracy"]) * 100, "s--", color=C.ORANGE, lw=2, ms=6, label="Test accuracy")
    ax.axvline(tune["best_k"], color=C.GREEN, ls="--", lw=1.8)
    ax.axvline(k_sqrt, color=C.GRAY, ls=":", lw=1.8)
    lo = min(min(tune["cv_accuracy"]), min(tune["test_accuracy"])) * 100
    hi = max(max(tune["cv_accuracy"]), max(tune["test_accuracy"])) * 100
    ax.set_ylim(lo - 0.8, hi + 0.8)
    box = dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2)
    ax.text(tune["best_k"] + 0.5, hi + 0.45, f"Best K = {tune['best_k']} (chosen by CV)", color=C.GREEN,
            fontweight="bold", va="center", bbox=box)
    cv_at = tune["cv_accuracy"][tune["k_values"].index(k_sqrt)] * 100 if k_sqrt in tune["k_values"] else lo
    te_at = tune["test_accuracy"][tune["k_values"].index(k_sqrt)] * 100 if k_sqrt in tune["k_values"] else hi
    ax.text(k_sqrt + 0.5, (cv_at + te_at) / 2, f"√N rule: K = {k_sqrt}", color=C.GRAY, fontweight="bold",
            va="center", bbox=box)
    ax.set_xticks(k)
    ax.set_xlabel("K (number of neighbours)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("KNN — choosing the optimal K")
    ax.legend(loc="center right")
    return save(fig, "13_knn_optimal_k")


def plot_decision_tree(clf, feature_names, class_names) -> str:
    depth = clf.get_depth()
    leaves = clf.get_n_leaves()
    fig, ax = plt.subplots(figsize=(max(18, leaves * 1.6), max(9, depth * 2.6)))
    plot_tree(clf, feature_names=list(feature_names), class_names=list(class_names), filled=True,
              rounded=True, fontsize=12, impurity=True, proportion=False, ax=ax)
    ax.set_title(f"Full Decision Tree (depth = {depth}, leaves = {leaves})", fontsize=18)
    return save(fig, "14_decision_tree_full")


def plot_feature_importance(importances, names, title: str, name: str, top: int = 15) -> str:
    s = pd.Series(importances, index=names).sort_values(ascending=True)
    s = s[s > 0].tail(top)
    fig, ax = plt.subplots(figsize=(9.5, max(4, 0.42 * len(s) + 1.2)))
    colors = [C.NAVY] * len(s)
    colors[-1] = C.ORANGE
    ax.barh(s.index, s.values * 100, color=colors, height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v * 100 + 0.4, i, f"{v * 100:.1f}%", va="center", fontsize=10, color=TEXT)
    ax.set_xlabel("Importance (%)")
    ax.set_title(title)
    ax.set_xlim(0, s.max() * 100 * 1.15)
    ax.grid(axis="y", visible=False)
    return save(fig, name)


def plot_confusion_matrix(cm, class_names, title: str, name: str) -> str:
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 18, "weight": "bold"},
                xticklabels=class_names, yticklabels=class_names, linewidths=2, linecolor="white")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=13)
    return save(fig, name)


def plot_confusion_grid(results: dict, order: list[str], class_names) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, n in zip(axes.ravel(), order):
        sns.heatmap(results[n]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    annot_kws={"size": 16, "weight": "bold"}, xticklabels=class_names,
                    yticklabels=class_names, linewidths=2, linecolor="white")
        ax.set_title(f"{n} — Acc {results[n]['accuracy']:.2f}%", fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion matrices — test set", fontsize=15, fontweight="bold", color=C.NAVY)
    fig.tight_layout()
    return save(fig, "16_confusion_matrices_all")


def plot_model_comparison(table: pd.DataFrame, best: str) -> str:
    metrics = ["Accuracy %", "Precision %", "Recall %", "F1 %"]
    colors = [C.BLUE, C.ORANGE, C.AQUA, C.YELLOW]
    n = len(table)
    x = np.arange(n)
    w = 0.19
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + (i - 1.5) * w, table[m], width=w - 0.02, color=c, label=m.replace(" %", ""))
    for xi, acc in zip(x, table["Accuracy %"]):
        ax.text(xi - 1.5 * w, acc + 0.25, f"{acc:.1f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    lo = max(0, np.floor(table[metrics].min().min()) - 5)
    ax.set_ylim(lo, 101.5)
    labels = [f"★ {m}" if m == best else m for m in table.index]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    for t in ax.get_xticklabels():
        if t.get_text().startswith("★"):
            t.set_color(C.GREEN)
            t.set_fontweight("bold")
    ax.set_ylabel("Score (%) — macro average")
    ax.set_title(f"Model comparison on the test set (best: {best})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    return save(fig, "17_model_comparison")


def plot_cv_scores(results: dict, order: list[str]) -> str:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    data = [results[n]["cv_scores"] for n in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.5,
                    medianprops=dict(color=TEXT, linewidth=1.6))
    for p in bp["boxes"]:
        p.set_facecolor(C.BLUE)
        p.set_alpha(0.45)
    for i, d in enumerate(data, 1):
        ax.scatter(np.full(len(d), i), d, color=C.NAVY, s=18, zorder=3)
        ax.text(i, max(d) + 0.5, f"{np.mean(d):.2f} ± {np.std(d):.2f}", ha="center", fontsize=9.5, color=TEXT)
    allv = [v for d in data for v in d]
    ax.set_ylim(min(allv) - 1, max(allv) + 1.6)
    ax.set_ylabel("Fold accuracy (%)")
    ax.set_title("5-Fold Stratified Cross-Validation (training set)", pad=14)
    ax.grid(axis="x", visible=False)
    return save(fig, "18_cross_validation")


def plot_before_after(before: dict, after: dict, order: list[str]) -> str:
    x = np.arange(len(order))
    w = 0.36
    b = [before[n] for n in order]
    a = [after[n] for n in order]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.bar(x - w / 2, b, w - 0.03, color=C.GRAY, label="Before preprocessing (dirty data, naive fill)")
    ax.bar(x + w / 2, a, w - 0.03, color=C.BLUE, label="After full preprocessing pipeline")
    for xi, bv, av in zip(x, b, a):
        ax.text(xi - w / 2, bv + 0.4, f"{bv:.1f}", ha="center", fontsize=9.5, color=TEXT)
        ax.text(xi + w / 2, av + 0.4, f"{av:.1f}", ha="center", fontsize=9.5, color=TEXT, fontweight="bold")
        d = av - bv
        ax.text(xi, max(av, bv) + 3.2, f"{d:+.1f}", ha="center", fontsize=10.5, fontweight="bold",
                color=C.GREEN if d > 0 else (C.RED if d < 0 else TEXT_2))
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(max(0, min(b + a) - 12), 106)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Impact of preprocessing on test accuracy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    ax.grid(axis="x", visible=False)
    return save(fig, "19_before_vs_after_preprocessing")


def plot_roc_curves(results: dict, order: list[str]) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for n, c in zip(order, C.CATEGORICAL):
        fpr, tpr = results[n]["roc_curve"]
        ax.plot(fpr, tpr, lw=2, color=c, label=f"{n} (AUC {results[n]['roc_auc']:.2f}%)")
    ax.plot([0, 1], [0, 1], ls="--", color=C.GRAY, lw=1.2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (Malignant recall)")
    ax.set_title("ROC curves — test set")
    ax.legend(loc="lower right", fontsize=9.5)
    return save(fig, "20_roc_curves")
