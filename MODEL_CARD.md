# Model Card — NestWorth Smart Price & Quick-Sale Engine (Team 5)

## 1. Model Details & Version Boundary
- **Project:** NestWorth Pune Housing Case Study (C-DAC PGCP-BDA ML Case Study Hackathon — Team 5).
- **Tasks:** Dual-target tabular prediction powering NestWorth's seller-facing **"Smart Price"** feature:
  1. **Regression (`price_lakh`):** Fair resale price in ₹ Lakh (scored by R²; RMSE, MAE, MAPE reported).
  2. **Classification (`sold_30d`):** Probability of closing within 30 days of listing (scored by ROC-AUC / Gini; Accuracy, Precision, Recall, F1 reported).
- **Clear Version Boundary:**
  - **V1 Baseline Model Ladder (Stages 3–7, `outputs/evaluation_report.md` §1–6):** Evaluated all required families (Linear, Polynomial, Ridge, Lasso, ElasticNet raw vs `log1p`, Logistic Regression, Depth-Tuned Decision Tree, Bagging, Random Forest, CV-Tuned AdaBoost, CV-Tuned XGBoost with early stopping, PyTorch MLP) on identical 5-fold splits.
  - **V2 Deployed Production Ensemble (Stage 7b, `src/optimize_lb.py` → `outputs/models/nestworth_production.joblib`):** Incorporates domain discoveries from V1 error analysis and uses **nested outer-fold cross-fitting** for ensemble weights, decision thresholds, and prediction intervals.
- **Deployed V2 Architecture (Nested-CV Mean Weights):**
  - **Price Ensemble:** `Poly2+LocInter (clean-train)`: 0.470, `Poly2+LocInter (full-train)`: 0.168, `XGB_reg (clean-train)`: 0.192, `HistGB_reg (clean-train)`: 0.063, `MLP_reg (clean-train)`: 0.107.
  - **Quick-Sale Ensemble:** `LogReg_v2 (L2)`: 0.315, `LogReg_v2 (Spline+L2)`: 0.195, `XGB_clf_v2`: 0.172, `HistGB_clf_v2`: 0.313, `AdaBoost_clf_v2`: 0.005.
- **Saved Artifact:** `outputs/models/nestworth_production.joblib` (reproduced end-to-end via `python run_all.py`).

## 2. Dataset & Zero-Leakage Feature Engineering
- **Data:** `4,000` labeled historical Pune listings (`data/train.csv`) and `1,500` unseen test listings (`data/test.csv`) across **12 localities** and 15 raw features.
- **Fold-Safe Preprocessing & Feature Engineering (`EnhancedDomainEngineer`):**
  - **Missing Values:** Only `school_rating` has nulls (`6.60%` train, `6.73%` test), imputed strictly inside each training fold via locality median fallback + `SimpleImputer(median)` plus a `school_rating_missing` flag.
  - **10× Area Entry Typos:** `21` training listings have `area_sqft > 3.5×` their BHK median alongside inflated targets (`0` in `test.csv`). Repaired fold-safely (`area / 10` + `area_typo` flag) and excluded strictly via train-fold BHK medians when estimating `locality_ppsf` and fitting clean-train regressors.
  - **Domain Features:** Exact `locality × area`, `locality × metro`, and `locality × builder_grade` terms; discrete BHK indicators capturing the **2 BHK liquidity peak** (`61.7%`); discrete month indicators capturing **Oct/Nov/Mar festive spikes** (`56.7%–65.6%`); and the **`age > 25` cliff** (`11.0%`).
- **Explicit V2 Leakage & Cross-Fitting Audit (`src/verify_v2_pipeline.py`):** Independently verifies `EnhancedDomainEngineer`, all three V2 matrix builders (`Poly+Loc`, `Tree`, `Spline`), train-fold-only typo filtering, zero non-finite values, and outer-fold cross-fitting of ensemble weights across all 5 splits.

## 3. Quantitative Performance (Nested CV & Public Leaderboard)
| Target | Model | Nested 5-Fold CV (Untouched Outer Folds) | Public Leaderboard (`test.csv` public half) |
| :--- | :--- | :--- | :--- |
| **`price_lakh`** | V2 Production Ensemble | Clean **R² = `0.9050 ± 0.0080`** · RMSE = `11.93 ± 0.52L` · MAE = `8.80 ± 0.29L` · MAPE = `9.25 ± 0.24%` | **R² = `0.918`** · RMSE = `10.94L` · MAE = `8.39L` |
| **`sold_30d`** | V2 Production Ensemble | **ROC-AUC = `0.7680 ± 0.0139`** · Gini = `0.5360 ± 0.0278`** · F1@0.50 = `0.6923 ± 0.0139` · Acc = `0.6930 ± 0.0112` | **ROC-AUC = `0.782`** · F1@0.50 = `0.713` · Acc = `0.708` |
| **Combined Score** | `50 × R² + 50 × Gini` | Nested OOF = `72.02` (Baseline: `60.5`, Target: `66.6`) | **Public LB = `74.1`** (+7.5 above target) |

## 4. Independent Threshold, Interval Coverage & Residual Predictability Audits
- **"Likely to Sell Fast" Operating Threshold (Untouched-Fold Validated):**
  - Inner-fold threshold targeting `≥72%` precision averages **`0.562`** (per-fold: `[0.56, 0.57, 0.55, 0.56, 0.57]`).
  - Evaluated strictly on untouched outer validation folds: **Operating Precision = `71.81%`** (95% Wilson CI: `[69.59%, 73.92%]`), **Operating Recall = `60.39%`** (95% CI: `[58.21%, 62.52%]`), **F1 = `0.6560`**.
  - *Note:* Operating precision depends on class prevalence and market conditions; it is a validated empirical estimate, not a fixed guarantee.
- **Empirical 80% Prediction-Interval Coverage (Untouched-Fold Validated):**
  - Mean global relative band: **±14.70%**, achieving **`80.10%`** untouched overall coverage (95% CI: `[78.83%, 81.31%]`).
  - Because a global relative band is used rather than locality-specific conformal quantiles, coverage varies modestly by locality (full per-locality table in `outputs/evaluation_report.md` §7 and surfaced live in `app/app.py`).
- **Residual Predictability Audit (`src/check_residuals.py`):**
  - A diagnostic Random Forest trained on leftover V2 nested OOF residuals yields negative OOB R² on both targets (**`-0.0163`** on `price_lakh`, **`-0.0127`** on `sold_30d`), with near-zero mean residual bias across localities.
  - This establishes that the tested non-linear residual model could not extract additional predictable structure from the available features under this audit; it does not mathematically prove an absolute Bayes-optimal ceiling.

## 5. Explainability, Intended Use, Limitations & Fairness
- **Explainability Transparency:**
  - **Global Explainability:** Exact TreeSHAP attributions for the XGBoost models are generated in `outputs/figures/stage7_shap_explainability.png`.
  - **Single-Listing App Explanations (`app/app.py`):** Uses **Baseline-Relative Feature Sensitivity**—independently replacing one input feature at a time against a 40-listing Pune market reference sample on the live V2 ensemble. Because one-at-a-time perturbation does not decompose correlated feature interactions, it is explicitly labeled as baseline-relative sensitivity rather than exact SHAP.
- **Intended Use:** Seller-facing pricing guidance, liquidity advisory, and What-If sensitivity exploration across the 12 covered Pune localities.
- **Out-of-Scope Uses:** Bank mortgage underwriting, legal/stamp-duty valuation, commercial real estate, or localities outside the 12 Pune markets.
- **Limitations:** Unobserved factors (interior renovation finish, legal/RERA encumbrances, society maintenance, seller negotiation margin), sparse luxury tail (`>₹250L`), and temporal market drift require periodic retraining.
- **Fairness & Geographic Parity:** Uses only physical and neighborhood property features (zero personal/demographic attributes). Relative percentage errors stay balanced across affordable suburbs and premium central neighborhoods, and slower liquidity probabilities in prime markets (`32%–38%` 30d rate) are paired with constructive pricing/timing levers rather than punitive labels.
