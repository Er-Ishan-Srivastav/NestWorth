"""
NestWorth (Team 5) — One-Command Full Reproducible Pipeline
Reproduces EDA, leak-free pipeline audit, all model families (Regression, Trees/RF,
AdaBoost/XGBoost, PyTorch ANN), Stage 7 evaluation/SHAP/comparison tables, and submission.csv.
"""
import subprocess
import sys


STEPS = [
    ("Stage 1: EDA & Figures", [sys.executable, "-m", "src.eda"]),
    ("Stage 2: Leak-Free Pipeline Audit", [sys.executable, "-m", "src.verify_pipeline"]),
    ("Stage 3: Regression Family", [sys.executable, "-m", "src.models_regression"]),
    ("Stage 4: Trees, Bagging & Random Forest", [sys.executable, "-m", "src.models_trees"]),
    ("Stage 5: Boosting (AdaBoost & XGBoost)", [sys.executable, "-m", "src.models_boosting"]),
    ("Stage 6: Neural Network (PyTorch ANN)", [sys.executable, "-m", "src.models_ann"]),
    ("Stage 7: Evaluation, SHAP & Final Submission", [sys.executable, "-m", "src.evaluate"]),
]


def main():
    for title, cmd in STEPS:
        print(f"\n{'=' * 72}\n>>> {title}\n{'=' * 72}", flush=True)
        subprocess.run(cmd, check=True)
    print("\nALL STAGES COMPLETED SUCCESSFULLY. Final submission at outputs/submission.csv")


if __name__ == "__main__":
    main()
