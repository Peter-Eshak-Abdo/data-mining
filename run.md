# run.md — إزاي تشغّل المشروع

## القسم 1: التشغيل لأول مرة (First-Time Setup)

### المتطلبات
- **Python 3.10 أو أحدث** (اتجرب على Python 3.13). اتأكد: `python --version`
- إنترنت أول مرة بس عشان تنزّل المكتبات (الداتا نفسها مش محتاجة نت).

### 1) افتح التيرمنال جوه فولدر المشروع
```bash
cd data-mining-project
```

### 2) اعمل Virtual Environment وفعّله

**Windows (PowerShell / CMD):**
```bash
python -m venv .venv
.venv\Scripts\activate
```
> لو PowerShell رفض التفعيل: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ثم جرّب تاني.

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) نزّل المكتبات
```bash
pip install -r requirements.txt
```

### 4) شغّل المشروع كله بضغطة واحدة
```bash
python main.py
```
بيعمل في حوالي 20 ثانية:
- `data/raw_dataset.csv` و `data/dirty_dataset.csv` و `data/cleaned_dataset.csv`
- 27 شارت في `outputs/charts/` (300 DPI)
- جداول CSV في `outputs/tables/`
- `outputs/results_summary.json` (كل الأرقام)
- `docs/preprocessing_report.md` و `docs/models_evaluation.md`

آخر سطر لازم يكون:
```text
 BEST MODEL: SVM | Accuracy 99.12% | F1 99.06% | CV 96.70% ± 0.70%
```

### 5) ولّد الباوربوينت
```bash
python presentation/generate_presentation.py
```
→ `presentation/Data_Mining_Project.pptx` (16 سلايد).

### 6) (اختياري) نفّذ النوتبوك محلياً
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Data_Mining_Project_Colab.ipynb
```

---

## القسم 2: التشغيل على Google Colab (عشان الـ Screenshots)

1. افتح [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook**.
2. ارفع `notebooks/Data_Mining_Project_Colab.ipynb` **لوحده** — مش محتاج ترفع أي ملف تاني.
3. **Runtime → Run all** (أو Ctrl + F9).
   - أول خلية بتعمل فولدر `/content/data-mining-project`.
   - خلايا `%%writefile` بتكتب كود المشروع في `src/` (اقفل القسم ده وقت الـ Screenshots).
   - بعدها Step 1 → Step 7 كل خطوة بتطبع جداولها وشارتاتها تحت منها.
4. خد Screenshots من الأجزاء دي (مقترح):
   | Screenshot | الخلية |
   |---|---|
   | شكل الداتا و `head()` | Step 1 |
   | الإحصاءات (Mean / Median / Mode …) | Step 1 — Descriptive statistics |
   | جدول الـ Missing + الهيت ماب | Step 2 |
   | جدول الـ IQR bounds | Step 2 — Outlier detection |
   | Mean vs Median + Boxplots قبل/بعد | Step 3 |
   | جدول الـ Binning | Step 3 — Noise smoothing |
   | Normalization + Correlation + PCA | Step 4 |
   | الـ Pipeline (الرسمة التفاعلية) | Step 4 — آخر خلية |
   | Classification reports + Confusion matrices | Step 5 |
   | جدول المقارنة + شارت المقارنة | Step 5 — Comparison |
   | Before vs After | Step 6 |
   | السطر الأخير 🏆 | Step 7 |
5. (اختياري) نزّل النتايج: شغّل في خلية جديدة
   ```python
   !zip -r results.zip outputs data docs
   from google.colab import files; files.download("results.zip")
   ```

> النتايج على Colab هي نفس الأرقام بالظبط (random_state = 42 في كل حاجة). لو نسخة scikit-learn على Colab مختلفة ممكن يحصل فرق صغير جداً في الكسور؛ في الحالة دي اعتمد على أرقام `results_summary.json` اللي في الملف.

---

## القسم 3: التشغيلات اللاحقة (Subsequent Runs)

| عايز تعمل إيه | الأمر |
|---|---|
| تفعيل البيئة | Windows: `.venv\Scripts\activate` — Linux/Mac: `source .venv/bin/activate` |
| إعادة كل حاجة | `python main.py` ثم `python presentation/generate_presentation.py` |
| إعادة الباوربوينت بس | `python presentation/generate_presentation.py` (بيقرأ الـ JSON والشارتات الموجودة) |
| إعادة بناء النوتبوك بعد تعديل `src/` | `python notebooks/build_notebook.py` ثم أمر `nbconvert` اللي فوق |
| تغيير نسبة الـ Missing / Outliers / Noise | عدّل `MISSING_RATE`, `OUTLIER_RATE`, `NOISE_STD_FRACTION` في `src/config.py` |
| تغيير نسبة الـ Test أو الـ Seed | `TEST_SIZE`, `RANDOM_STATE` في `src/config.py` |
| تغيير حد الـ IQR أو الـ Correlation | `IQR_K`, `CORR_THRESHOLD` في `src/config.py` |
| استخدام ملف Kaggle الأصلي | احذف `data/raw_dataset.csv` و `data/raw_source.txt`، وحط `data.csv` من Kaggle في `data/`، وشغّل `python main.py` |

> ⚠️ أي تعديل في config أو الداتا بيغيّر الأرقام. بعدها لازم تعيد توليد الباوربوينت، وتحدّث الأرقام المكتوبة بإيدك في `README.md` و `summary.md` و `presentation.md` (التقارير اللي في `docs/` والباوربوينت بيتحدّثوا لوحدهم من الـ JSON).

---

## القسم 4: حل المشاكل الشائعة (Troubleshooting)

| المشكلة | الحل |
|---|---|
| `'python' is not recognized` | نزّل Python من python.org وعلّم على **Add Python to PATH**، أو استخدم `py` بدل `python` |
| `ModuleNotFoundError: No module named 'src'` | شغّل الأوامر من جوه فولدر `data-mining-project` نفسه |
| `ModuleNotFoundError: sklearn / pptx` | البيئة مش متفعّلة أو المكتبات مش متنزّلة: فعّل `.venv` ثم `pip install -r requirements.txt` |
| `TypeError: boxplot() got an unexpected keyword 'tick_labels'` | matplotlib قديم: `pip install -U "matplotlib>=3.9"` |
| `TypeError: OneHotEncoder ... sparse_output` | scikit-learn قديم: `pip install -U "scikit-learn>=1.4"` |
| `FileNotFoundError: results_summary.json` عند توليد الباوربوينت | شغّل `python main.py` الأول |
| `PermissionError` وانت بتولّد الـ pptx | اقفل ملف الباوربوينت في PowerPoint وشغّل تاني |
| النوتبوك على Colab بيدي `KeyError` | اعمل **Runtime → Restart and run all** (الخلايا لازم تتنفذ بالترتيب) |
| الخط العربي في الـ Speaker Notes شكله غريب | ده في الـ Notes بس؛ افتح الملف في PowerPoint (مش LibreOffice) |
| الأرقام اتغيّرت عن الموجود في الملفات | غالباً غيّرت config أو حطيت `data.csv` من Kaggle (ترتيب الصفوف مختلف) → راجع القسم 3 |
