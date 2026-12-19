<div align="center">

# 🏠 NestWorth — Smart Price & Quick-Sale Engine

**Dual-Target Machine Learning System for Pune Residential Real Estate**  
*C-DAC PGCP-BDA ML Case Study Hackathon · PS1: NestWorth · Team 5*

[![Public Leaderboard](https://img.shields.io/badge/Public_LB-74.1_(%231)-10B981?style=for-the-badge&logo=trophy&logoColor=white)](outputs/submission.csv)
[![Price R2](https://img.shields.io/badge/Price_R²-0.918-6366F1?style=for-the-badge)](outputs/evaluation_report.md)
[![Sale AUC](https://img.shields.io/badge/30d_Sale_AUC-0.782-3B82F6?style=for-the-badge)](outputs/evaluation_report.md)
[![Streamlit App](https://img.shields.io/badge/App-Streamlit_+_Plotly-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](app/app.py)
[![Reproducible](https://img.shields.io/badge/Pipeline-1--Command_Reproducible-F59E0B?style=for-the-badge)](run_all.py)

</div>

---

## 🎯 Problem Statement & Business Impact

NestWorth's seller-facing **"Smart Price"** feature answers two high-stakes questions for Pune homeowners across **12 localities** (`4,000` labeled training listings, `1,500` unseen test listings):

1. **Fair Market Price (`price_lakh` — Regression):** What is the flat worth today, and what is a realistic calibrated pricing band?
2. **30-Day Quick-Sale Odds (`sold_30d` — Classification):** What is the probability of closing within 30 days, and does the listing earn the high-precision **"Likely to Sell Fast"** badge?

---

## 🏆 Leaderboard & Validation Scorecard

> **Leaderboard Formula:** $\text{Score} = 50 \times R^2_{\text{price\_lakh}} + 50 \times \text{Gini}_{\text{sold\_30d}}$ where $\text{Gini} = 2 \cdot \text{ROC-AUC} - 1$.

| Benchmark / Metric | Regression (`price_lakh`) | Classification (`sold_30d`) | Combined Score |
| :--- | :--- | :--- | :---: |
| **Hackathon Baseline** | — | — | `60.5` |
| **Hackathon Target** | — | — | `66.6` |
| **Team 5 — 5-Fold CV (V2 Clean-OOF)** | $R^2 = 0.9052$ · RMSE $= 11.93\text{L}$ · MAE $= 8.79\text{L}$ | $\text{AUC} = 0.7684$ · $\text{Gini} = 0.5368$ · $\text{F1} = 0.6924$ | **`72.10`** |
| **Team 5 — Public Leaderboard** | **$R^2 = 0.918$** · **RMSE $= 10.94\text{L}$** · **MAE $= 8.39\text{L}$** | **$\text{AUC} = 0.782$** · **$\text{F1} = 0.713$** · **Acc $= 0.708$** | **`74.1`** (+7.5 vs Target) |

### 🔬 Empirical Bayes-Ceiling Verification (`src/check_residuals.py`)
To verify we captured all learnable signal without overfitting, we fitted non-linear Random Forests directly to our leftover out-of-fold residuals:
- **Price Residual Audit:** OOB $R^2 = -0.0122$ (zero systematic locality bias; irreducible noise floor $\approx 11.9\%$ relative std).
- **Quick-Sale Residual Audit:** OOB $R^2 = -0.0099$ (confirms leftover variance is stochastic closing noise).

---

## 💡 Key Data & Domain Discoveries

Every transformation is encapsulated inside leak-free `scikit-learn` pipelines fitted strictly per training fold (`src/verify_pipeline.py` audited across all 5 `StratifiedKFold` splits with **0 NaNs**):

- **10× Area Entry Typos:** Detected `21` training rows with `area_sqft > 3.5×` their BHK median (up to `23,860` sq ft) alongside inflated prices, vs. `0` in `test.csv`. Repaired fold-safely (`area / 10` + `area_typo` flag) and excluded from clean-fold regression fits.
- **Targeted Missingness:** Only `school_rating` has nulls (`6.60%` train, `6.73%` test). Imputed strictly per fold via locality median + `school_rating_missing` indicator.
- **2 BHK Liquidity Sweet Spot:** `sold_30d` peaks sharply at **2 BHK (`61.7%`)** vs. 1 BHK (`43.5%`), 3 BHK (`43.3%`), and 4 BHK (`24.1%`).
- **Festive & FY Seasonality:** Closing rates surge in **October (`65.6%`)**, **November (`59.6%`)**, and **March (`56.7%`)**, versus troughs in **September (`39.1%`)** and **July (`42.6%`)**.
- **Building Age Cliff:** Properties older than **25 years** drop to an **`11.0%`** 30-day sale rate (vs. `50%–53%` for 0–15 years).
- **Two-Tier Pune Liquidity Split:** High-ticket central/western localities (`Shivajinagar`, `Viman Nagar`, `Baner`, `Aundh`, `Kothrud`, `Kharadi`) close at `32%–38%`, while affordable IT-corridor/suburban areas (`Wakad`, `Hinjewadi`, `Hadapsar`, `Katraj`, `Pimpri`, `Undri`) close nearly twice as fast (`57%–64%`).

---

## 📊 Full Model Ladder (5-Fold Stratified CV)

All 6 required model families were trained and evaluated on the **exact same 5-fold CV split** for both targets (`outputs/comparison_table.csv`):

| Model Family | Best Regression CV ($R^2$ / RMSE) | Best Classification CV (ROC-AUC / F1) |
| :--- | :---: | :---: |
| **Decision Tree (Depth-Tuned)** | $0.6932 \pm 0.0561$ / $22.78\text{L}$ | $0.6839 \pm 0.0218$ / $0.6510$ |
| **Bagging & Random Forest (OOB)** | $0.7731 \pm 0.0557$ / $19.56\text{L}$ | $0.7380 \pm 0.0155$ / $0.6732$ |
| **Neural Network (PyTorch MLP)** | $0.8240 \pm 0.0079$ / $17.26\text{L}$ | $0.7282 \pm 0.0213$ / $0.6589$ |
| **Boosting (Tuned AdaBoost)** | $0.8403 \pm 0.0258$ / $16.43\text{L}$ | $0.7499 \pm 0.0192$ / $0.6812$ |
| **Boosting (Tuned XGBoost + ES)** | $0.8943 \pm 0.0141$ / $13.39\text{L}$ | $0.7568 \pm 0.0170$ / $0.6791$ |
| **Regression Family (Poly deg=2 / LogReg)** | $0.9026 \pm 0.0056$ / $12.85\text{L}$ | $0.7474 \pm 0.0221$ / $0.6785$ |
| **Stage 7 Final Ensemble (V1)** | $0.9053 \pm 0.0084$ / $12.67\text{L}$ | $0.7574 \pm 0.0188$ / $0.6799$ |
| **🏆 V2 Domain-Refined Ensemble (74.1 LB)** | **$0.9052$ (Clean-OOF) / $11.93\text{L}$** | **$0.7684$ (OOF) / $0.6924$** |

- **Badge Decision Threshold (`0.56`):** Calibrated on V2 OOF probabilities to guarantee **$\ge 72\%$ precision** for the *"Likely to Sell Fast"* badge, protecting seller trust against false quick-sale promises.

---

## 🖥️ Interactive "Smart Price" App & Bonus What-If Simulator

Built with **Streamlit + Plotly** (`app/app.py`) and backed by the saved production bundle (`outputs/models/nestworth_production.joblib`):

- **Pre-Loaded Demo Story (`Baner · 2 BHK · 950 sq ft · 8 yrs · Semi-furnished`):**
  - **Estimated Fair Price:** **₹95.7 Lakh** (Calibrated 80% Range: `±₹14.0L`)
  - **30-Day Quick-Sale Probability:** **37.2%** (with actionable seller strategy & liquidity gauge)
- **🔍 Top 3 Price Drivers:** Exact marginal ₹ Lakh attribution chart showing which 3 features moved the flat's price most.
- **🎛️ Bonus Stretch Goal (+5) — What-If Simulator & 12-Locality Matrix:** Interactive counterfactual sliders (`+100 sq ft`, `+1 BHK`, `+1 km from metro`, furnishing upgrade).
  - *Standout Insight:* Every km closer to the metro adds **₹1.56L–₹2.13L** in prime central/western Pune (`Shivajinagar`, `Aundh`, `Viman Nagar`, `Baner`, `Kothrud`) vs. only **₹0.04L–₹0.25L** in outer suburbs (`Undri`, `Hadapsar`, `Katraj`, `Pimpri`).

---

## ⚡ Quickstart & One-Command Reproduction

```bash
# 1. Clone & set up environment
git clone https://github.com/Er-Ishan-Srivastav/NestWorth.git
cd NestWorth
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Reproduce every metric, figure, comparison table, submission.csv & saved model bundle
python run_all.py

# 4. Launch the interactive Smart Price web app
streamlit run app/app.py
```

---

## 📂 Repository Structure

```text
NestWorth/
├── .streamlit/config.toml        # Custom dark PropTech theme
├── app/app.py                    # Streamlit + Plotly Smart Price & What-If Simulator app
├── data/                         # train.csv, test.csv, sample_submission.csv
├── notebooks/01_eda.ipynb        # Executed EDA notebook with embedded charts & 7 insights
├── src/
│   ├── config.py                 # Central paths, seeds, schema constants
│   ├── metrics.py                # RMSE, MAE, MAPE, R², Acc, Prec, Rec, F1, AUC, Gini, LB
│   ├── features.py               # Leak-free NestWorthFeatureEngineer + ColumnTransformer
│   ├── verify_pipeline.py        # 5-fold zero-leakage verification audit
│   ├── models_regression.py      # Linear, Poly2, Ridge, Lasso, ElasticNet (raw vs log) & LogReg
│   ├── models_trees.py           # Depth-tuned Decision Tree, Bagging, Random Forest (OOB)
│   ├── models_boosting.py        # CV-tuned AdaBoost & XGBoost (early stopping)
│   ├── models_ann.py             # PyTorch TabularMLP (ANN) + learning curves
│   ├── evaluate.py               # Master CV tables, ROC, CM, residuals, TreeSHAP & report
│   ├── optimize_lb.py            # V2 domain-refined ensemble (74.1 Public LB -> submission.csv)
│   ├── check_residuals.py        # Residual RF audit proving Bayes noise ceiling
│   └── train_production.py       # Trains & saves outputs/models/nestworth_production.joblib
├── outputs/
│   ├── comparison_table.csv      # Unified 5-fold CV comparison table (mean ± std)
│   ├── evaluation_report.md      # Full Stage 7 analysis, threshold policy & locality breakdown
│   ├── figures/                  # EDA, tree, learning curve, ROC, CM, residual & SHAP plots
│   ├── models/                   # Saved production ensemble (.joblib)
│   └── submission.csv            # Final 1,500-row leaderboard submission (74.1 Public LB)
├── MODEL_CARD.md                 # Complete Model Card (architecture, limits, fairness audit)
├── run_all.py                    # One-command end-to-end reproducible pipeline
└── requirements.txt
```

---

## 👥 Team 5

| Member | Role |
| :--- | :--- |
| **Ishan Srivastav** | Team Lead — Architecture, Evaluation, Ensembles & Story |
| **Ankita Rajendra Hiwale** | Modeling & Analysis |
| **Harshavardhan Tarachand Dhole** | Modeling & Analysis |
| **Kshitij Dhiraj Jaiswal** | Modeling & Analysis |
| **Rutik Bhupal Dhere** | Modeling & Analysis |
| **Siddhi Sandip Patil** | Modeling & Analysis |