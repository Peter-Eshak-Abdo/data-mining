# دليل تجهيز الطباعة وفايل الكبسولة (Capsule File Checklist)

## 1. ترتيب محتويات الفايل الكبسولة (من فوق لتحت)

| # | الورقة | المصدر | ملاحظات |
|---|---|---|---|
| 1 | **صفحة الغلاف** | النموذج في القسم 2 تحت (أو Slide 1 من الباوربوينت) | بالأسماء الكاملة والـ IDs بخط واضح |
| 2 | جدول توزيع الأدوار | `presentation.md` (أول جدول) أو Slide 16 | |
| 3 | الفهرس | القسم 4 تحت | |
| 4 | وصف المشروع والداتا | `README.md` (القسمين 1 و 2) | |
| 5 | تقرير الـ Preprocessing | `docs/preprocessing_report.md` | فيه الأرقام والشارتات قبل/بعد |
| 6 | تقرير الموديلات | `docs/models_evaluation.md` | الـ Classification reports + Confusion matrices |
| 7 | Screenshots من Colab | النوتبوك (القائمة في `run.md` القسم 2) | 1–2 Screenshot لكل Step |
| 8 | الباوربوينت مطبوع | `presentation/Data_Mining_Project.pptx` | Handouts: 2 أو 4 سلايد في الصفحة |
| 9 | الشارتات المهمة بحجم كبير (اختياري) | `outputs/charts/` | 14, 17, 19, 13 |
| 10 | CD / فلاشة (لو مطلوب) | فولدر المشروع كامل مضغوط ZIP | |

## 2. نموذج صفحة الغلاف (انسخه في Word)

```text
                          [ لوجو الجامعة ]          [ لوجو الكلية ]

                          جامعة …………………………………
                     كلية الحاسبات والمعلومات — قسم ………………

                           Data Mining — Course Project

            Breast Cancer Diagnosis with Data Mining
       (Breast Cancer Wisconsin Diagnostic Dataset — Kaggle)

   ┌────┬──────────────────────────────┬────────────┬────────────┐
   │ #  │ الاسم                         │ الشعبة      │ الـ ID      │
   ├────┼──────────────────────────────┼────────────┼────────────┤
   │ 1  │                              │            │            │
   │ 2  │                              │            │            │
   │ 3  │                              │            │            │
   │ 4  │                              │            │            │
   │ 5  │                              │            │            │
   │ 6  │                              │            │            │
   │ 7  │                              │            │            │
   │ 8  │                              │            │            │
   └────┴──────────────────────────────┴────────────┴────────────┘

          تحت إشراف: د. ……………………………        المعيد: م. ……………………………
                           العام الجامعي 2026 / 2027
```

## 3. إعدادات الطباعة

### الباوربوينت
- **File → Print → Full Page Slides** (سلايد في الصفحة) للنسخة الأساسية، أو **Handouts → 2 Slides** لتوفير الورق.
- **Color** (مش Grayscale) — الشارتات بتعتمد على الأزرق/البرتقالي. لو لازم أبيض وأسود: الشارتات فيها أرقام مكتوبة على الأعمدة فهتتقري.
- علّم على **Scale to Fit Paper** و **High Quality**.
- اتأكد إن الخلفية بيضاء (التصميم معمول كده) — مفيش استهلاك حبر زيادة.
- لو هتطبع من PDF: **File → Export → Create PDF** وبعدين اطبع الـ PDF (أضمن مع المطابع).

### التقارير (Markdown → PDF)
- افتح الملف في VS Code → امتداد **Markdown PDF** → `Export (pdf)`، أو افتحه على GitHub واطبع الصفحة.
- الشارتات 300 DPI فهتطلع واضحة في الطباعة.

### الـ Screenshots من Colab
- كبّر الصفحة (Ctrl + `+`) لحد ما الجدول يبقى واضح قبل الـ Screenshot.
- اقفل قسم "Project source code" عشان الصورة تبقى للنتايج.
- حط كل Screenshot تحت عنوان الخطوة (Step 1 … Step 7) في ملف Word.

## 4. فهرس مقترح

1. Cover Page
2. Team Roles
3. Introduction & Objectives
4. Dataset Description
5. Problem Injection & Data Audit
6. Data Cleaning (Missing Values, Outliers, Noise)
7. Data Transformation (Encoding, Normalization)
8. Feature Analysis (Correlation, PCA, Distances)
9. Models: KNN, Naive Bayes, Decision Tree
10. Bonus Models: Random Forest, SVM, Logistic Regression
11. Evaluation: Cross-Validation, Before vs After
12. Comparison & Best Model
13. Conclusion
14. Appendix: Colab Screenshots

## 5. Checklist قبل التسليم

- [ ] الأسماء والـ IDs مكتوبة صح في الغلاف وفي Slide 1 و Slide 16 وفي `presentation.md`.
- [ ] اسم الدكتورة والمعيد مكتوبين.
- [ ] `python main.py` اشتغل وآخر سطر: `BEST MODEL: SVM | Accuracy 99.12%`.
- [ ] الأرقام في الباوربوينت = الأرقام في التقارير (الاتنين متولدين من `results_summary.json`).
- [ ] النوتبوك متنفّذ والـ Outputs ظاهرة.
- [ ] الصفحات مترقمة ومترتبة حسب الفهرس.
- [ ] طباعة ألوان، والشارتات واضحة.
- [ ] نسخة Soft (ZIP) على فلاشة/Drive لو الدكتورة طلبت.
- [ ] كل عضو مذاكر الجزء بتاعه + الـ 4 أسئلة المتوقعة في `presentation.md`.
- [ ] الفايل الكبسولة متدبّس/متجلّد ومكتوب عليه اسم المادة ورقم المجموعة.
