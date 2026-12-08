"""
main.py — run the whole Data Mining project with one command:

    python main.py

Generates: data/*.csv, outputs/charts/*.png (300 DPI), outputs/tables/*.csv,
outputs/results_summary.json, docs/preprocessing_report.md, docs/models_evaluation.md
"""
import time
import warnings

from src import pipeline

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print(" Data Mining Project — Breast Cancer Wisconsin (Diagnostic) ".center(78, "="))
    print("=" * 78)
    state = pipeline.run_all(verbose=True)
    best = state["best_model"]
    r = state["model_results"][best]
    print("=" * 78)
    print(f" BEST MODEL: {best} | Accuracy {r['accuracy']:.2f}% | F1 {r['f1']:.2f}% "
          f"| CV {r['cv_mean']:.2f}% ± {r['cv_std']:.2f}%")
    print(f" Finished in {time.time() - t0:.1f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
