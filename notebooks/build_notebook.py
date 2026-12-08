"""
build_notebook.py
-----------------
Generates notebooks/Data_Mining_Project_Colab.ipynb from the real source files in
src/ (single source of truth). The notebook is self-contained: its first cells
write src/*.py with %%writefile, so you can upload ONLY the .ipynb to Google Colab.

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/Data_Mining_Project_Colab.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
SRC_FILES = ["__init__.py", "config.py", "data_loader.py", "preprocessing.py", "models.py",
             "visualization.py", "reporting.py", "pipeline.py"]

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))   # noqa: E731

md("""
# 🩺 Data Mining Project — Breast Cancer Wisconsin (Diagnostic)
**Course:** Data Mining — Faculty of Computers & Information
**Task:** Binary classification — predict if a breast tumour is **Malignant (M)** or **Benign (B)** from 30 cell-nucleus measurements.
**Dataset:** Kaggle — [uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) (569 patients × 32 columns)

| # | Name | Section / ID |
|---|------|--------------|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |
| 7 | | |
| 8 | | |

**Pipeline:** Load → Inject problems (dirty data) → Audit → Clean (Missing, ±inf, Outliers IQR, Noise/Binning) → Normalize & Encode → Correlation & PCA → Split → 6 Models (KNN, Naive Bayes, Decision Tree + Random Forest, SVM, Logistic Regression) → 5-Fold CV → Before vs After → Comparison.

> ▶️ **Run on Colab:** `Runtime → Run all`. Nothing else to upload — the first cells write the project code to disk.
""")

md("## 0. Setup")
code("""
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    PROJECT = Path("/content/data-mining-project")
elif Path("../src/pipeline.py").exists():          # running inside the project's notebooks/ folder
    PROJECT = Path("..").resolve()
else:
    PROJECT = Path("data-mining-project").resolve()
(PROJECT / "src").mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
print("Working directory:", os.getcwd(), "| Colab:", IN_COLAB)
""")
code("""
# Colab already has numpy / pandas / scikit-learn / matplotlib / seaborn.
import numpy, pandas, sklearn, matplotlib, seaborn
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| scikit-learn", sklearn.__version__,
      "| matplotlib", matplotlib.__version__, "| seaborn", seaborn.__version__)
""")

md("""
## 1. Project source code
The next cells write the project modules to `src/` (same code as the GitHub/ZIP project).
Collapse this section when taking screenshots — the analysis starts at **Step 1** below.
""")
for f in SRC_FILES:
    content = (ROOT / "src" / f).read_text(encoding="utf-8")
    if not content.strip():
        content = "# package marker\n"
    cells.append(nbf.v4.new_code_cell(f"%%writefile src/{f}\n{content.rstrip()}"))

code("""
import importlib, pandas as pd, numpy as np
from IPython.display import display, Image as IPImage
from PIL import Image
import io
import src.config as C
from src import pipeline as PL, preprocessing as P
pd.set_option("display.max_columns", 40, "display.width", 200, "display.float_format", "{:,.4f}".format)

def show(path, max_width=1600, width=900):
    im = Image.open(path)
    if im.width > max_width:
        im = im.resize((max_width, int(im.height * max_width / im.width)))
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    display(IPImage(data=buf.getvalue(), width=width))

state = PL.new_state(verbose=True)
""")

md("""
## Step 1 — Load the dataset & describe it (EDA)
`data/raw_dataset.csv` is created automatically (Kaggle CSV if present in `data/data.csv`, otherwise the identical UCI/Kaggle copy bundled in scikit-learn).
""")
code("""
state = PL.step_1_load_and_describe(state)
raw = state["raw"]
print("Shape:", raw.shape)
display(raw.head())
""")
code("""
print("Column types:"); print(raw.dtypes.value_counts().to_string())
print("\\nTarget distribution:"); print(raw["diagnosis"].value_counts().to_string())
print(raw["diagnosis"].value_counts(normalize=True).mul(100).round(2).to_string())
""")
md("### Descriptive statistics (Mean, Median, Mode, Range, Mid-Range, Q1/Q2/Q3, IQR, Variance, Std)")
code("""display(state["stats"].loc[["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","concave_points_mean"]].T)""")
code("""show(state["charts"]["target"], width=550); show(state["charts"]["features"])""")

md("""
## Step 2 — Inject problems & audit the dirty data
The original data has no missing values, so we **injected** Missing values (~6%), ±inf, Outliers (~2%), Noise and Duplicates → `data/dirty_dataset.csv`.
""")
code("""
import json
print(json.dumps(state["injection_log"], indent=2))
display(state["dirty"].head())
""")
code("""
state = PL.step_2_audit(state)
print("Missing / inf per column:"); display(state["audit"])
print("Duplicate rows:", state["n_duplicates"])
""")
md("### Outlier detection — IQR rule (`Lower = Q1 − 1.5·IQR`, `Upper = Q3 + 1.5·IQR`) and Std-Dev rule (|z| > 3)")
code("""
cols = C.OUTLIER_COLUMNS
display(state["iqr_dirty"].loc[cols])
print("Std-Dev rule (|z|>3) on the same columns:"); display(state["z_dirty"].loc[cols].to_frame())
""")
code("""show(state["charts"]["missing_heatmap"]); show(state["charts"]["missing_bar"], width=700)""")

md("""
## Step 3 — Cleaning: duplicates, ±inf, invalid negatives, Missing values (Median / Mode), Outliers (IQR capping), Noise (Binning)
""")
code("""
state = PL.step_3_clean(state)
rep = state["clean_report"]
print({k: v for k, v in rep.items() if k != "mean_vs_median"})
print("\\nMean vs Median before imputation (outliers pull the mean, not the median):")
display(pd.DataFrame(rep["mean_vs_median"]).T)
print("Remaining missing values:", int(state["cleaned"].isna().sum().sum()),
      "| Remaining IQR outliers:", int(state["iqr_after"].n_outliers.sum()))
""")
code("""show(state["charts"]["box_before"]); show(state["charts"]["box_both"])""")
md("### Noise smoothing by Binning (equal-frequency bins): by Bin Mean, by Bin Median, by Bin Boundary")
code("""
display(state["binning_demo"])
ni = state["noise_info"]
print(f"Whole-column check: MAE(noisy, true) = {ni['mae_noisy_vs_true']:.4f} | best smoothing "
      f"(bin size {ni['best_bin_size']}, {ni['best_method']}) = {ni['mae_smoothed_vs_true']:.4f} | applied: {ni['applied']}")
show(state["charts"]["binning"])
""")
code("""print("Cleaned dataset:", state["cleaned"].shape); display(state["cleaned"].head())""")

md("""
## Step 4 — Normalization, Encoding, Correlation, PCA, Distances & Train/Test split
""")
code("""
state = PL.step_4_transform_and_split(state)
print("Min-Max / Z-Score / Decimal scaling summary:"); display(state["norm"]["summary"])
display(state["norm"]["samples"].head(5))
show(state["charts"]["normalization"])
""")
code("""
print("Redundant pairs (|r| > 0.95):", state["corr"]["redundant_pairs"])
print("Dropped by the correlation filter (fitted on train):", state["dropped_features"])
print("Model input features:", len(state["kept_features"]))
show(state["charts"]["correlation"], width=800)
""")
code("""
print("Train:", state["X_train"].shape, "| Test:", state["X_test"].shape)
print("Label encoding (fitted on train):", dict(zip(state["label_encoder"].classes_, range(2))))
pca = state["pca"]
print(f"PCA: PC1 = {pca['pc1']*100:.2f}% , PC2 = {pca['pc2']*100:.2f}% , "
      f"{pca['n_components_95']} components keep {pca['cumulative'][pca['n_components_95']-1]*100:.2f}% of the variance")
show(state["charts"]["pca"]); show(state["charts"]["pca_scatter"], width=650)
""")
md("### Distance & similarity metrics (the idea behind KNN)")
code("""display(state["distances"]["table"])""")
md("### The leakage-free preprocessing pipeline (fitted on the training set only)")
code("""state["preprocessor"]""")

md("""
## Step 5 — Models: KNN, Naive Bayes, Decision Tree (core) + Random Forest, SVM, Logistic Regression (bonus)
""")
code("""state = PL.step_5_models(state)""")
code("""
print(f"Doctor's rule K = round(sqrt({len(state['X_train'])})) -> {state['k_sqrt']}  |  "
      f"Test acc {state['knn_sqrt']['accuracy']:.2f}%  CV {state['knn_sqrt']['cv_mean']:.2f}%")
print(f"Tuned K (5-fold CV) = {state['knn_tune']['best_k']}  |  CV {state['knn_tune']['best_cv_accuracy']*100:.2f}%")
show(state["charts"]["knn_k"])
""")
code("""
for name, r in state["model_results"].items():
    print("=" * 70); print(name); print("=" * 70)
    print(r["report_text"])
    print("Confusion matrix:\\n", r["confusion_matrix"])
""")
code("""show(state["charts"]["cm_all"])""")
md("### Decision Tree — full tree & feature importance")
code("""print("Best params:", state["dt_params"]); show(state["charts"]["tree"]); show(state["charts"]["dt_importance"], width=650); show(state["charts"]["rf_importance"], width=650)""")
md("### Comparison of all models")
code("""
display(state["table"].round(2))
print("BEST MODEL:", state["best_model"])
show(state["charts"]["comparison"]); show(state["charts"]["cv"]); show(state["charts"]["roc"], width=600)
""")

md("## Step 6 — Impact of preprocessing (Before vs After)")
code("""
state = PL.step_6_before_after(state)
display(pd.DataFrame({"Before %": state["before_scores"], "After %": state["after_scores"],
                      "Original data %": state["original_scores"]}).assign(Gain=lambda d: d["After %"] - d["Before %"]).round(2))
show(state["charts"]["before_after"])
""")

md("## Step 7 — Save results (`outputs/results_summary.json`) & final verdict")
code("""
state = PL.step_7_save(state)
best = state["best_model"]; r = state["model_results"][best]
print(f"🏆 {best}: Accuracy {r['accuracy']:.2f}% | Precision {r['precision']:.2f}% | Recall {r['recall']:.2f}% | "
      f"F1 {r['f1']:.2f}% | 5-fold CV {r['cv_mean']:.2f}% ± {r['cv_std']:.2f}%")
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = ROOT / "notebooks" / "Data_Mining_Project_Colab.ipynb"
nbf.write(nb, out)
print("Notebook written:", out)
