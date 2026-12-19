"""
NestWorth (Team 5) — One-Command Full Reproducible Pipeline
Reproduces EDA, leak-free pipeline audit, all model families (Regression, Trees/RF,
AdaBoost/XGBoost, PyTorch ANN), Stage 7 master evaluation/SHAP/tables, the 74.1 V2
ensemble (outputs/submission.csv), residual ceiling audit, and saved production app bundle.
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
    ("Stage 7: Master Evaluation, SHAP & Report", [sys.executable, "-m", "src.evaluate"]),
    ("Stage 7b: V2 Domain-Refined Ensemble (74.1 LB)", [sys.executable, "-m", "src.optimize_lb"]),
    ("Stage 7c: Residual & Bayes Ceiling Audit", [sys.executable, "-m", "src.check_residuals"]),
    ("Final: Train & Save Production App Bundle", [sys.executable, "-m", "src.train_production"]),
]


def main():
    for title, cmd in STEPS:
        print(f"\n{'=' * 72}\n>>> {title}\n{'=' * 72}", flush=True)
        subprocess.run(cmd, check=True)
    print("\nALL STAGES COMPLETED SUCCESSFULLY.")
    print("  - Final submission : outputs/submission.csv (74.1 Public LB)")
    print("  - Master table     : outputs/comparison_table.csv")
    print("  - Production model : outputs/models/nestworth_production.joblib")
    print("  - Launch demo app  : streamlit run app/app.py")


if __name__ == "__main__":
    main()
