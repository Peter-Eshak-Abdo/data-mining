"""
generate_presentation.py
------------------------
Builds presentation/Data_Mining_Project.pptx (16 slides, 16:9, print-friendly
white background) from the REAL results in outputs/results_summary.json and the
charts in outputs/charts/.  Run `python main.py` first.

    python presentation/generate_presentation.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "outputs" / "charts"
OUT = ROOT / "presentation" / "Data_Mining_Project.pptx"
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- palette
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
GRAY = RGBColor(0x5F, 0x6B, 0x76)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
TINT = RGBColor(0xE6, 0xEE, 0xF8)
BORDER = RGBColor(0xD5, 0xDD, 0xE7)
GREEN = RGBColor(0x00, 0x8A, 0x17)
ORANGE = RGBColor(0xE0, 0x62, 0x1F)
TEXT = RGBColor(0x1E, 0x1E, 0x1E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
N_SLIDES = 16

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers
def f2(x):
    return f"{x:.2f}"


def text(slide, s, x, y, w, h, size=16, bold=False, color=TEXT, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, font=FONT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = line if isinstance(line, list) else [(line, {})]
        for r_text, opts in runs:
            r = p.add_run()
            r.text = r_text
            r.font.name = font
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.italic = opts.get("italic", italic)
            r.font.color.rgb = opts.get("color", color)
    return tb


def bullets(slide, items, x, y, w, h, size=16, color=TEXT, space=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        runs = item if isinstance(item, list) else [(item, {})]
        first = True
        for r_text, opts in runs:
            r = p.add_run()
            r.text = ("•  " if first else "") + r_text
            first = False
            r.font.name = FONT
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", False)
            r.font.color.rgb = opts.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    return shp


def image(slide, name, x, y, w, h, align="center"):
    """Insert a chart inside the box (x, y, w, h) keeping its aspect ratio."""
    path = CHARTS / f"{name}.png"
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else (x if align == "left" else x + w - pw)
    py = y + (h - ph) / 2
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))


def stat(slide, x, y, w, h, value, label, color=NAVY, vsize=30, lsize=12):
    box(slide, x, y, w, h, fill=TINT)
    text(slide, value, x + 0.1, y + 0.08, w - 0.2, h * 0.55, size=vsize, bold=True, color=color,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, label, x + 0.1, y + h * 0.58, w - 0.2, h * 0.38, size=lsize, color=GRAY,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)


def table(slide, rows, x, y, w, col_w=None, size=12, row_h=0.34, header_fill=NAVY, highlight_row=None):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shp.table
    col_w = col_w or [w / nc] * nc
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            elif highlight_row is not None and i == highlight_row:
                cell.fill.fore_color.rgb = RGBColor(0xDF, 0xF2, 0xE3)
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(rows[i][j])
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0 or (highlight_row is not None and i == highlight_row)
            r.font.color.rgb = WHITE if i == 0 else TEXT
    return tbl


def base(n, title, message=None, presenter=None):
    s = prs.slides.add_slide(BLANK)
    text(s, title, 0.5, 0.32, 9.6, 0.75, size=30, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    if message:
        text(s, message, 0.5, 1.02, 12.3, 0.45, size=16, color=GRAY, italic=True)
    if presenter:
        box(s, 10.35, 0.42, 2.5, 0.55, fill=TINT)
        text(s, presenter, 10.35, 0.42, 2.5, 0.55, size=12, bold=True, color=NAVY,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "Data Mining Project  |  Breast Cancer Wisconsin (Diagnostic)", 0.5, 7.02, 8, 0.3, size=10, color=GRAY)
    text(s, f"{n} / {N_SLIDES}", 11.83, 7.02, 1.0, 0.3, size=10, color=GRAY, align=PP_ALIGN.RIGHT)
    return s


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# ---------------------------------------------------------------- data shortcuts
D, INJ, AU, CL = S["dataset"], S["injection"], S["audit"], S["cleaning"]
M, BEST, KNN, PCA_ = S["models"], S["best_model"], S["knn"], S["pca"]
ORDER = ["KNN", "Naive Bayes", "Decision Tree", "Random Forest", "SVM", "Logistic Regression"]
B = M[BEST]

# =============================================================== 1. Cover
s = prs.slides.add_slide(BLANK)
text(s, "DATA MINING  •  COURSE PROJECT", 0.6, 0.45, 8, 0.4, size=14, bold=True, color=BLUE)
text(s, "Breast Cancer Diagnosis with Data Mining", 0.6, 0.85, 7.4, 1.5, size=38, bold=True, color=NAVY)
text(s, "From a dirty dataset to a 99% accurate classifier: preprocessing, 6 algorithms and a fair comparison",
     0.6, 2.4, 7.0, 0.9, size=17, color=GRAY)
stat(s, 0.6, 3.45, 2.2, 1.25, f"{D['rows']}", "patients", vsize=28)
stat(s, 2.95, 3.45, 2.2, 1.25, "6", "algorithms", vsize=28)
stat(s, 5.3, 3.45, 2.2, 1.25, f"{f2(B['accuracy'])}%", f"best accuracy ({BEST})", color=GREEN, vsize=28)
text(s, [[("Faculty of Computers & Information", {"bold": True, "color": NAVY})],
         [("Supervised by: Dr. ______________________", {})],
         [("Teaching Assistant: ______________________", {})],
         [("Academic year 2026 / 2027  —  December 2026", {})]],
     0.6, 5.0, 7.0, 1.6, size=15, color=TEXT)
text(s, "Team members", 8.3, 0.45, 4.5, 0.4, size=14, bold=True, color=NAVY)
table(s, [["#", "Student name", "Section / ID"]] + [[str(i), "", ""] for i in range(1, 9)],
      8.3, 0.9, 4.5, col_w=[0.45, 2.55, 1.5], size=13, row_h=0.6)
text(s, "Dataset: Kaggle — uciml/breast-cancer-wisconsin-data", 0.6, 7.0, 8, 0.3, size=10, color=GRAY)
notes(s, "عضو 1: صباح الخير يا دكتورة. ده مشروع الداتا ماينينج بتاعنا على داتا سرطان الثدي من Kaggle. "
         f"هنوضح إزاي خدنا داتا فيها مشاكل، نضفناها، وجربنا 6 خوارزميات، وأحسن واحدة {BEST} جابت {f2(B['accuracy'])}%.")

# =============================================================== 2. Objectives & pipeline
s = base(2, "Project Objectives & Pipeline", "Every step of the course applied end-to-end on one real medical dataset",
         "Member 1 · Introduction")
objs = [("Predict", "Malignant vs Benign tumour from 30 cell measurements"),
        ("Prove", "we can detect & fix missing values, outliers and noise"),
        ("Compare", "3 core + 3 bonus algorithms with fair, leakage-free evaluation")]
for i, (h, d) in enumerate(objs):
    x = 0.5 + i * 4.15
    box(s, x, 1.65, 3.95, 1.25, fill=TINT)
    text(s, h, x + 0.2, 1.72, 3.6, 0.45, size=20, bold=True, color=NAVY)
    text(s, d, x + 0.2, 2.18, 3.6, 0.7, size=14, color=TEXT)
steps = [("1", "Load data", "Kaggle WDBC"), ("2", "Inject problems", "NaN, ±inf, outliers, noise"),
         ("3", "Audit", "counts & charts"), ("4", "Clean", "Median/Mode, IQR, Binning"),
         ("5", "Transform", "Encoding, Scaling"), ("6", "Reduce", "Correlation, PCA"),
         ("7", "Split", "80/20 stratified"), ("8", "Train 6 models", "KNN, NB, DT, RF, SVM, LR"),
         ("9", "Evaluate", "Metrics, CM, 5-fold CV"), ("10", "Compare", "best model verdict")]
for i, (n, h, d) in enumerate(steps):
    row, col = divmod(i, 5)
    x, y = 0.5 + col * 2.5, 3.3 + row * 1.75
    box(s, x, y, 2.2, 1.45, fill=WHITE, line=BORDER)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.15), Inches(y + 0.15), Inches(0.5), Inches(0.5))
    c.fill.solid()
    c.fill.fore_color.rgb = NAVY if i < 7 else BLUE
    c.line.fill.background()
    text(s, n, x + 0.15, y + 0.15, 0.5, 0.5, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, h, x + 0.72, y + 0.17, 1.45, 0.5, size=14, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, d, x + 0.15, y + 0.75, 1.95, 0.65, size=12, color=GRAY)
    if col < 4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.22), Inches(y + 0.6), Inches(0.26), Inches(0.26))
        a.fill.solid()
        a.fill.fore_color.rgb = BORDER
        a.line.fill.background()
notes(s, "عضو 1: الهدف إننا نتوقع نوع الورم، ونثبت إننا بنعرف نكتشف ونحل مشاكل الداتا، ونقارن الخوارزميات بعدل. "
         "المسار 10 خطوات من التحميل لحد اختيار أحسن موديل.")

# =============================================================== 3. Dataset
s = base(3, "Dataset Description", f"Breast Cancer Wisconsin (Diagnostic) — Kaggle / UCI, {D['rows']} patients",
         "Member 1 · Dataset")
stat(s, 0.5, 1.65, 1.9, 1.15, str(D["rows"]), "rows (patients)")
stat(s, 2.55, 1.65, 1.9, 1.15, str(D["columns"]), "columns")
stat(s, 4.6, 1.65, 1.9, 1.15, "30", "numeric features")
table(s, [["Measurement (×3)", "Meaning"],
          ["radius / perimeter / area", "size of the cell nucleus"],
          ["texture", "std of gray-scale values"],
          ["smoothness / compactness", "contour regularity"],
          ["concavity / concave points", "indentations of the contour"],
          ["symmetry / fractal dimension", "shape complexity"],
          ["_mean, _se, _worst", "3 statistics per measurement"],
          ["diagnosis (target)", "M = Malignant, B = Benign"]],
      0.5, 3.05, 6.0, col_w=[2.7, 3.3], size=13, row_h=0.42)
image(s, "01_target_distribution", 6.8, 1.6, 6.0, 4.4)
text(s, f"Imbalance {D['target_percent']['B']}% / {D['target_percent']['M']}% → stratified split + macro metrics",
     6.8, 6.15, 6.0, 0.5, size=14, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
notes(s, f"عضو 1: الداتا فيها {D['rows']} مريضة و{D['columns']} عمود: id والتشخيص و30 قياس لنواة الخلية. "
         f"الحميد {D['target_counts']['B']} والخبيث {D['target_counts']['M']}، عشان كده عملنا stratify.")

# =============================================================== 4. Problem injection
s = base(4, "Problem Injection & Dirty Data Audit",
         "The original data is clean, so we injected realistic problems on purpose — then detected all of them",
         "Member 2 · Data audit")
table(s, [["Injected problem", "Count"],
          [f"Missing values (~6%, 11 columns)", f"{sum(INJ['missing'].values())} cells"],
          ["±inf values", f"{INJ['infinite']['fractal_dimension_mean']} cells"],
          ["Outliers (3–6× max or negative)", f"{INJ['total_outliers_injected']} cells"],
          ["Gaussian noise on texture_mean", f"{INJ['noise']['rows_affected']} rows"],
          ["Duplicate rows", f"{INJ['duplicates']} rows"]],
      0.5, 1.65, 5.2, col_w=[3.6, 1.6], size=14, row_h=0.45)
text(s, "Audit results (detected)", 0.5, 4.5, 5.2, 0.4, size=18, bold=True, color=NAVY)
bullets(s, [[("Dirty data: ", {"bold": True}), (f"{INJ['rows_after_injection']} rows", {})],
            [("Found: ", {"bold": True}), (f"{AU['missing_total']} NaN, {AU['inf_total']} ±inf, {AU['duplicates']} duplicates", {})],
            [(f"(duplicated rows copied {AU['missing_total'] - sum(INJ['missing'].values())} extra NaN + "
              f"{AU['inf_total'] - INJ['infinite']['fractal_dimension_mean']} extra inf)", {"size": 13, "color": GRAY})],
            [("IQR outliers: ", {"bold": True}), (f"{AU['iqr_outliers_dirty_total']}  vs  |z|>3 rule: {AU['zscore_outliers_dirty_total']}", {})]],
        0.5, 4.95, 5.4, 1.8, size=15)
image(s, "03_missing_values_heatmap", 6.0, 1.6, 6.85, 5.2)
notes(s, "عضو 2: حقنّا Missing بنسبة 6% في 11 عمود منهم عمود فئوي، و inf، وقيم شاذة، و noise، وصفوف مكررة. "
         "الهيت ماب البرتقالي هو الـ NaN والكحلي هو الـ inf.")

# =============================================================== 5. Missing & outliers
mvm = CL["mean_vs_median"]
s = base(5, "Missing Values & Outliers Handling",
         f"{CL['missing_before']} missing → 0  •  {CL['outliers_capped']} values capped with the IQR rule", "Member 3 · Cleaning")
box(s, 0.5, 1.65, 4.6, 1.5, fill=TINT)
text(s, [[("IQR rule", {"bold": True, "size": 18, "color": NAVY})],
         [("IQR = Q3 − Q1", {})],
         [("Lower = Q1 − 1.5 × IQR", {})],
         [("Upper = Q3 + 1.5 × IQR  → cap (winsorize)", {})]], 0.7, 1.72, 4.3, 1.4, size=15)
rb = AU["iqr_bounds_dirty"]["radius_mean"]
text(s, f"radius_mean: Q1 = {rb['Q1']:.2f}, Q3 = {rb['Q3']:.2f}, IQR = {rb['IQR']:.2f} → [{rb['Lower']:.2f}, {rb['Upper']:.2f}]",
     0.5, 3.22, 4.7, 0.6, size=13, color=GRAY)
table(s, [["Feature", "Mean", "Median"]] + [[c, f"{mvm[c]['mean']:.2f}", f"{mvm[c]['median']:.2f}"]
                                            for c in ["radius_mean", "area_mean", "perimeter_mean"]],
      0.5, 3.9, 4.6, col_w=[2.0, 1.3, 1.3], size=13, row_h=0.38)
bullets(s, ["Numeric NaN → Median (robust to outliers)",
            f"Categorical NaN → Mode (“{CL['categorical_mode']['size_category']}”)",
            f"±inf ({CL['inf_replaced']}) & impossible negatives ({CL['negative_invalid_total']}) → NaN first"],
        0.5, 5.55, 4.7, 1.4, size=14, space=3)
image(s, "07_boxplots_before_vs_after", 5.3, 1.55, 7.55, 5.35)
notes(s, "عضو 3: عوضنا الأرقام بالـ Median لأن الـ Mean بيتأثر بالقيم الشاذة زي ما الجدول موضح، والفئوي بالـ Mode. "
         "الـ Outliers اتعملها Capping بقانون IQR، والبوكس بلوت بعد التنظيف مفيهوش نقط شاذة.")

# =============================================================== 6. Binning + normalization
NZ = S["noise"]
bd = {(r["Method"], r["Bin"]): r["Values"] for r in S["binning_demo"]}
s = base(6, "Noise Handling (Binning) & Normalization", "Smoothing noisy values, then putting all features on one scale",
         "Members 3 & 4")
image(s, "08_binning_smoothing", 0.5, 1.55, 6.1, 3.3)
table(s, [["Bin 1", "Values"],
          ["Original", bd[("Original (sorted)", "Bin 1")]],
          ["By mean", bd[("By Bin Mean", "Bin 1")]],
          ["By median", bd[("By Bin Median", "Bin 1")]],
          ["By boundary", bd[("By Bin Boundary", "Bin 1")]]],
      0.5, 4.95, 6.1, col_w=[1.6, 4.5], size=13, row_h=0.36)
norm = {r["Feature"]: r for r in S["normalization"]["summary"]}
a = norm["area_mean"]
image(s, "09_normalization_comparison", 6.9, 1.6, 5.95, 1.6)
table(s, [["area_mean", "Formula", "Result"],
          ["Min-Max", "(v−min)/(max−min)", a["Min-Max range"]],
          ["Z-Score", "(v−mean)/std", "mean 0, std 1"],
          ["Decimal", f"v / 10^j  (j = {a['Decimal j']})", a["Decimal range"]]],
      6.9, 3.35, 5.95, col_w=[1.45, 2.5, 2.0], size=13, row_h=0.4)
bullets(s, ["Models use Z-Score (StandardScaler) fitted on train only",
            "KNN & SVM need it: area ≈ 100s vs smoothness ≈ 0.1",
            f"Whole-column check: binning MAE {NZ['mae_noisy_vs_true']:.3f} → {NZ['mae_smoothed_vs_true']:.3f} "
            f"(not applied)" if not NZ["applied"] else "Binning applied to the cleaned data"],
        6.9, 5.1, 5.95, 1.8, size=14, space=4)
notes(s, "عضو 3 (Binning): رتبنا القيم وقسمناها 3 صناديق متساوية العدد، وكل قيمة اتبدلت بمتوسط أو وسيط أو أقرب حد للصندوق. "
         "عضو 4 (Normalization): قارنّا Min-Max و Z-Score و Decimal Scaling، واستخدمنا Z-Score في الموديلات.")

# =============================================================== 7. Correlation, PCA, split
CO, SP = S["correlation"], S["split"]
s = base(7, "Correlation Analysis, PCA & Train/Test Split",
         f"{len(CO['dropped_features'])} redundant features removed  •  {PCA_['n_components_95']} PCs keep "
         f"{PCA_['variance_at_n95']:.1f}% of the variance", "Member 4 · Transformation")
image(s, "10_correlation_heatmap", 0.4, 1.5, 5.3, 5.45)
image(s, "11_pca_explained_variance", 5.85, 1.55, 7.0, 3.5)
stat(s, 5.95, 5.2, 2.15, 1.5, f"{SP['train']} / {SP['test']}", "train / test (80/20, stratified)", vsize=24)
stat(s, 8.25, 5.2, 2.15, 1.5, f"30 → {CO['n_model_features'] - 3}", "numeric features after |r| > 0.95 filter", vsize=24)
stat(s, 10.55, 5.2, 2.25, 1.5, f"30 → {PCA_['n_components_95']}", "PCA components (95% variance)", vsize=24)
notes(s, f"عضو 4: الأعمدة المتكررة زي perimeter و area مع radius اتشالت ({', '.join(CO['dropped_features'])}). "
         f"PCA وصلت من 30 لـ {PCA_['n_components_95']} مكون بيحتفظوا بـ {PCA_['variance_at_n95']:.1f}% من المعلومات. "
         "وقسمنا 80/20 مع stratify، وكل حاجة اتعملها fit على التريننج بس.")


# =============================================================== model slide helper
def model_cards(s, m, y=1.6, x0=8.95, w=3.9):
    r = M[m]
    vals = [(f2(r["accuracy"]) + "%", "Accuracy"), (f2(r["precision_macro"]) + "%", "Precision (macro)"),
            (f2(r["recall_macro"]) + "%", "Recall (macro)"), (f2(r["f1_macro"]) + "%", "F1-score (macro)")]
    cw = (w - 0.15) / 2
    for i, (v, l) in enumerate(vals):
        stat(s, x0 + (i % 2) * (cw + 0.15), y + (i // 2) * 1.25, cw, 1.1, v, l, vsize=22, lsize=11)


def model_cards_row(s, m, x0, y, w):
    r = M[m]
    vals = [(f2(r["accuracy"]) + "%", "Accuracy"), (f2(r["precision_macro"]) + "%", "Precision"),
            (f2(r["recall_macro"]) + "%", "Recall"), (f2(r["f1_macro"]) + "%", "F1-score")]
    cw = (w - 0.45) / 4
    for i, (v, l) in enumerate(vals):
        stat(s, x0 + i * (cw + 0.15), y, cw, 1.15, v, l, vsize=22, lsize=11)


# =============================================================== 8. KNN
s = base(8, "Core Model 1 — K-Nearest Neighbors", "Classify a patient by the majority vote of its K closest patients",
         "Member 5 · KNN")
image(s, "13_knn_optimal_k", 0.4, 1.55, 8.35, 4.3)
bullets(s, [[("Doctor's rule: ", {"bold": True}), (f"K = round(√{SP['train']}) = {KNN['k_sqrt_rule']} → test "
                                                    f"{f2(KNN['sqrt_rule_test_accuracy'])}%, CV {f2(KNN['sqrt_rule_cv_mean'])}%", {})],
            [("Bonus tuning: ", {"bold": True}), (f"K = 1…41 by 5-fold CV → best K = {KNN['best_k_cv']} "
                                                   f"(CV {f2(KNN['best_k_cv_accuracy'])}%) — chosen by CV, never by test", {})]],
        0.5, 5.95, 8.3, 1.0, size=14, space=3)
model_cards(s, "KNN")
image(s, "15_confusion_matrix_knn", 8.95, 4.2, 3.9, 2.75)
notes(s, f"عضو 5: KNN بيدور على أقرب K جيران بالمسافة الإقليدية. قاعدة الدكتورة K = جذر N = {KNN['k_sqrt_rule']}، "
         f"وعملنا Tuning بالـ CV فطلع أحسن K = {KNN['best_k_cv']}. الدقة {f2(M['KNN']['accuracy'])}% وولا حالة خبيثة اتصنفت غلط.")

# =============================================================== 9. Naive Bayes
s = base(9, "Core Model 2 — Gaussian Naive Bayes", "Probabilistic model based on Bayes' theorem",
         "Member 5 · Naive Bayes")
box(s, 0.5, 1.65, 5.6, 1.3, fill=TINT)
text(s, [[("P(class | X) ∝ P(class) × Π P(xᵢ | class)", {"bold": True, "size": 20, "color": NAVY})],
         [("Each feature modelled as a Gaussian per class", {"size": 14, "color": GRAY})]],
     0.7, 1.8, 5.3, 1.1, size=16)
nb = M["Naive Bayes"]
cm = nb["confusion_matrix"]
bullets(s, [f"Accuracy {f2(nb['accuracy'])}%, 5-fold CV {f2(nb['cv_mean'])}% ± {f2(nb['cv_std'])}%",
            f"Errors: {cm[0][1]} benign predicted malignant, {cm[1][0]} malignant missed",
            "Fast, no hyper-parameters, works well with small data",
            "Weakness: assumes features are independent — but radius, perimeter and area are strongly correlated",
            "→ lowest score among the 6 models, as expected"],
        0.5, 3.2, 5.7, 3.6, size=15, space=6)
model_cards_row(s, "Naive Bayes", x0=6.3, y=1.65, w=6.55)
image(s, "15_confusion_matrix_naive_bayes", 6.3, 3.0, 3.15, 3.85)
image(s, "20_roc_curves", 9.6, 3.0, 3.25, 3.85)
notes(s, f"عضو 5: Naive Bayes بيحسب احتمال كل كلاس بنظرية بايز وبيفترض إن الفيتشرز مستقلة. "
         f"جاب {f2(nb['accuracy'])}% وهو الأقل لأن الافتراض ده مش متحقق في الداتا دي.")

# =============================================================== 10. Decision tree
DT = S["decision_tree"]
s = base(10, "Core Model 3 — Decision Tree",
         f"criterion = {DT['criterion']}, max_depth = {DT['max_depth']}, min_samples_leaf = {DT['min_samples_leaf']} "
         f"(GridSearchCV)  •  Accuracy {f2(M['Decision Tree']['accuracy'])}%", "Member 6 · Decision Tree")
image(s, "14_decision_tree_full", 0.4, 1.55, 12.5, 5.0)
text(s, f"Full tree: depth {DT['depth']}, {DT['leaves']} leaves — every split uses entropy / information gain on scaled features. "
        "Orange = Benign, Blue = Malignant.", 0.5, 6.55, 12.3, 0.4, size=13, color=GRAY, align=PP_ALIGN.CENTER)
notes(s, f"عضو 6: الشجرة بتسأل أسئلة Yes/No على الفيتشرز. أول سؤال على concave_points_worst. "
         f"اخترنا العمق {DT['max_depth']} بالـ GridSearch عشان نمنع الـ Overfitting.")

# =============================================================== 11. Feature importance
imp = DT["importance_top"]
s = base(11, "Decision Tree — Feature Importance", "Which measurements drive the diagnosis?", "Member 6 · Decision Tree")
image(s, "15_feature_importance_dt", 0.4, 1.6, 7.6, 3.3)
top = list(imp.items())
bullets(s, [[(f"{k}: ", {"bold": True}), (f"{v:.1f}% of the tree's decisions", {})] for k, v in top] +
        ["Concave points (indentations of the nucleus) = strongest sign of malignancy",
         "Random Forest agrees: same top feature (chart on the right)"],
        0.5, 5.0, 7.5, 2.0, size=14, space=3)
image(s, "15b_feature_importance_rf", 8.2, 1.55, 4.65, 5.3)
notes(s, "عضو 6: الـ Feature Importance بيقول كل عمود ساهم قد إيه في تقليل الـ entropy. "
         f"أهم عمود {top[0][0]} بنسبة {top[0][1]:.1f}%.")

# =============================================================== 12. Bonus models
s = base(12, "Bonus Models — RF, SVM & Logistic Regression",
         "Algorithms beyond the course code, validated with 5-fold stratified cross-validation", "Member 7 · Bonus models")
rows = [["Model", "Accuracy", "F1", "CV mean ± std", "Train acc"]]
for n in ["Random Forest", "SVM", "Logistic Regression"]:
    r = M[n]
    rows.append([n, f2(r["accuracy"]) + "%", f2(r["f1_macro"]) + "%", f"{f2(r['cv_mean'])} ± {f2(r['cv_std'])}%",
                 f2(r["train_accuracy"]) + "%"])
table(s, rows, 0.5, 1.65, 6.4, col_w=[2.0, 1.05, 1.0, 1.45, 0.9], size=13, row_h=0.45,
      highlight_row=[n for n in ["", "Random Forest", "SVM", "Logistic Regression"]].index(BEST)
      if BEST in ["Random Forest", "SVM", "Logistic Regression"] else None)
bullets(s, [[("Random Forest: ", {"bold": True}), ("300 trees + majority vote (bagging)", {})],
            [("SVM (RBF): ", {"bold": True}), ("maximum-margin boundary in a kernel space", {})],
            [("Logistic Regression: ", {"bold": True}), ("sigmoid of a weighted sum → probability", {})],
            [("Cross-validation: ", {"bold": True}), ("pipeline re-fitted in every fold → no leakage; "
                                                       "small train–CV gap → no harmful overfitting", {})]],
        0.5, 3.75, 6.4, 3.2, size=14, space=6)
image(s, "18_cross_validation", 7.1, 1.6, 5.75, 5.2)
notes(s, f"عضو 7: زودنا 3 خوارزميات بونص. الـ SVM جاب {f2(M['SVM']['accuracy'])}% وأعلى CV "
         f"{f2(M['SVM']['cv_mean'])}% بأقل تذبذب ±{f2(M['SVM']['cv_std'])}%.")

# =============================================================== 13. Before vs after
BA = S["before_after"]
gains = sorted(ORDER, key=lambda n: -BA[n]["gain"])
s = base(13, "Impact of Preprocessing — Before vs After",
         "Same split, same models: only the preprocessing changes", "Member 7 · Impact")
image(s, "19_before_vs_after_preprocessing", 0.4, 1.55, 8.4, 5.35)
stat(s, 9.05, 1.65, 3.8, 1.3, f"+{BA[gains[0]]['gain']:.2f} pts", f"{gains[0]}: {f2(BA[gains[0]]['before'])}% → {f2(BA[gains[0]]['after'])}%",
     color=GREEN, vsize=28)
stat(s, 9.05, 3.1, 3.8, 1.3, f"+{BA[gains[1]]['gain']:.2f} pts", f"{gains[1]}: {f2(BA[gains[1]]['before'])}% → {f2(BA[gains[1]]['after'])}%",
     color=GREEN, vsize=28)
bullets(s, ["Before = NaN/inf → 0, no outlier handling, no scaling",
            "Distance & linear models gain most; trees are scale-invariant",
            f"After cleaning, {BEST} matches the original clean data ({f2(BA[BEST]['original_data'])}%)"],
        9.05, 4.6, 3.85, 2.3, size=14, space=4)
notes(s, f"عضو 7: نفس الموديلات على الداتا الوسخة من غير تنظيف ضد بعد التنظيف. "
         f"{gains[0]} زاد {BA[gains[0]]['gain']:.2f} نقطة. ده إثبات بالأرقام إن الـ Preprocessing فرق.")

# =============================================================== 14. Comparison
s = base(14, "Comprehensive Models Comparison", "Test set: 114 patients — macro-averaged metrics", "Member 8 · Comparison")
rows = [["Model", "Type", "Acc %", "Prec %", "Rec %", "F1 %", "CV %"]]
for n in ORDER:
    r = M[n]
    rows.append([n, r["type"], f2(r["accuracy"]), f2(r["precision_macro"]), f2(r["recall_macro"]), f2(r["f1_macro"]),
                 f2(r["cv_mean"])])
table(s, rows, 0.5, 1.65, 6.0, col_w=[1.75, 0.65, 0.72, 0.72, 0.72, 0.72, 0.72], size=12, row_h=0.42,
      highlight_row=ORDER.index(BEST) + 1)
text(s, f"★ {BEST}: highest accuracy, F1 and CV mean", 0.5, 4.75, 6.0, 0.4, size=15, bold=True, color=GREEN)
text(s, "All 6 models exceed 85%. Core models: KNN > Decision Tree > Naive Bayes.", 0.5, 5.2, 6.0, 0.8, size=14, color=GRAY)
image(s, "17_model_comparison", 6.7, 1.55, 6.15, 5.35)
notes(s, "عضو 8: الجدول ده فيه كل المقاييس. كل الموديلات فوق 85%، و" + BEST + " الأعلى في الدقة والـ F1 والـ CV.")

# =============================================================== 15. Verdict
s = base(15, f"Best Algorithm Verdict — {BEST}", "Why it fits this dataset", "Member 8 · Verdict")
stat(s, 0.5, 1.65, 2.95, 1.45, f2(B["accuracy"]) + "%", "test accuracy", color=GREEN, vsize=34)
stat(s, 3.6, 1.65, 2.95, 1.45, f2(B["malignant_recall"]) + "%", "malignant recall (no cancer missed)", color=GREEN, vsize=34)
stat(s, 0.5, 3.25, 2.95, 1.45, f"{f2(B['cv_mean'])}%", f"5-fold CV (± {f2(B['cv_std'])})", vsize=30)
stat(s, 3.6, 3.25, 2.95, 1.45, f2(B["roc_auc"]) + "%", "ROC-AUC", vsize=30)
bullets(s, ["After Z-score scaling the classes are almost linearly separable",
            "Maximum margin → stable on a small dataset (455 rows)",
            "Uses all features jointly; robust to correlated features",
            "Recommendation: deploy with scaling + IQR pipeline; prioritise recall"],
        0.5, 4.9, 6.1, 2.0, size=14, space=4)
image(s, "15_confusion_matrix_svm" if BEST == "SVM" else f"15_confusion_matrix_{BEST.lower().replace(' ', '_')}",
      6.8, 1.55, 6.05, 5.35)
notes(s, f"عضو 8: الفايز {BEST} بدقة {f2(B['accuracy'])}% وما فوّتش ولا حالة خبيثة، وده أهم حاجة طبياً. "
         "والسبب إن الكلاسين بعد التحجيم شبه منفصلين خطياً والـ SVM بيدور على أوسع هامش.")

# =============================================================== 16. Team & conclusion
s = base(16, "Team Roles & Conclusion", None, None)
roles = [["#", "Member", "Part", "Slides"],
         ["1", "", "Introduction & dataset", "1–3"], ["2", "", "Problem injection & audit", "4"],
         ["3", "", "Missing, outliers, binning", "5–6"], ["4", "", "Normalization, correlation, PCA", "6–7"],
         ["5", "", "KNN & Naive Bayes", "8–9"], ["6", "", "Decision Tree & importance", "10–11"],
         ["7", "", "Bonus models, CV, impact", "12–13"], ["8", "", "Comparison & verdict", "14–16"]]
table(s, roles, 0.5, 1.3, 7.2, col_w=[0.45, 2.4, 3.45, 0.9], size=13, row_h=0.55)
box(s, 8.0, 1.3, 4.85, 4.95, fill=TINT)
text(s, "Conclusion", 8.25, 1.45, 4.4, 0.5, size=22, bold=True, color=NAVY)
bullets(s, [f"Detected & fixed {AU['missing_total'] + AU['inf_total']} missing/inf cells, {INJ['duplicates']} duplicates and the injected outliers",
            "Leakage-free pipeline: everything fitted on train only",
            f"All 6 models > 85%; best {BEST} = {f2(B['accuracy'])}%",
            f"Preprocessing improved every model (up to +{BA[gains[0]]['gain']:.1f} pts)"],
        8.25, 2.0, 4.45, 4.2, size=15, space=8)
text(s, "Thank you — Questions?", 8.0, 6.35, 4.85, 0.55, size=24, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
notes(s, "عضو 8: ده تقسيم الشغل بينا، والخلاصة إن الـ Preprocessing الصح هو اللي وصلنا للدقة العالية. شكراً، ونستقبل الأسئلة.")

prs.save(OUT)
print("Saved:", OUT, "| slides:", len(prs.slides))
