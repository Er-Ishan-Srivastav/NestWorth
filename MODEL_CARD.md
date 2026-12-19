# Model Card — NestWorth Smart Price & Quick-Sale Engine (Team 5)

## 1. Model Details & Chosen Architecture
- **Project:** NestWorth Pune Housing Case Study (C-DAC PGCP-BDA ML Case Study Hackathon — Team 5).
- **Tasks:** Dual-target tabular prediction powering NestWorth's seller-facing **"Smart Price"** feature:
  1. **Regression (`price_lakh`):** Fair resale price in ₹ Lakh (scored by $R^2$; RMSE, MAE, MAPE reported).
  2. **Classification (`sold_30d`):** Probability of closing within 30 days of listing (scored by ROC-AUC / Gini; Accuracy, Precision, Recall, F1 reported).
- **Model Ladder Evaluated (5-Fold StratifiedKFold CV):** Linear, Polynomial (deg=2), Ridge, Lasso, ElasticNet (raw vs `log1p`), Logistic Regression (L2 & Spline), Depth-Tuned Decision Tree, Bagging, Random Forest (OOB), CV-Tuned AdaBoost, CV-Tuned XGBoost (early stopping), HistGradientBoosting, PyTorch MLP / Sklearn MLP, and Fold-Safe Ensembles.
- **Selected Production Models (V2 Domain-Refined Ensembles):**
  - **Price Model:** Fold-safe blend of `Poly2 + Locality×Area RidgeCV (clean-train: 0.462, full-train: 0.175)` + `XGBRegressor (0.192)` + `MLPRegressor (0.107)` + `HistGradientBoostingRegressor (0.063)`.
  - **Quick-Sale Model:** Fold-safe blend of `HistGradientBoostingClassifier (0.288)` + `LogisticRegression L2 (0.263)` + `XGBClassifier (0.227)` + `Spline LogisticRegression (0.223)`.
- **Saved Artifact:** `outputs/models/nestworth_production.joblib` (reproduced end-to-end via `python run_all.py`).

## 2. Dataset & Zero-Leakage Feature Engineering
- **Data:** `4,000` labeled historical Pune listings (`data/train.csv`) and `1,500` unseen test listings (`data/test.csv`) across **12 localities** (Baner, Aundh, Shivajinagar, Viman Nagar, Kothrud, Kharadi, Hinjewadi, Wakad, Hadapsar, Katraj, Pimpri, Undri) and 15 raw features.
- **Data Quality & Domain Discoveries Engineered Strictly Inside Training Folds:**
  - **Missing Values:** Only `school_rating` has nulls (`6.60%` train, `6.73%` test). Imputed per training fold via locality median fallback + `SimpleImputer(median)` with a `school_rating_missing` flag.
  - **10× Area Entry Typos:** `21` training listings have `area_sqft > 3.5×` their BHK median (up to `23,860` sq ft) alongside inflated prices, whereas `test.csv` has `0`. Repaired fold-safely (`area / 10` + `area_typo` flag) and excluded from clean-fold regression fits and locality price-per-sqft estimation.
  - **Non-Linear Liquidity Signals Uncovered in Error Analysis:**
    1. **2 BHK Sweet Spot:** `sold_30d` peaks sharply at 2 BHK (`61.7%`) vs 1 BHK (`43.5%`), 3 BHK (`43.3%`), and 4 BHK (`24.1%`).
    2. **Festive / FY Seasonality:** Listings spike in October (`65.6%`), November (`59.6%`), and March (`56.7%`) vs September (`39.1%`) and July (`42.6%`).
    3. **Building Age Cliff:** Flats older than 25 years drop to an `11.0%` 30-day sale rate (vs `50%–53%` for 0–15 years).
    4. **Two-Tier Locality Liquidity Split:** Prime central/western Pune (`32%–38%` sold in 30d) vs IT-corridor/affordable suburbs (`57%–64%`).
- **Leakage Audit:** Verified across all 5 folds in `src/verify_pipeline.py` (all target-derived `locality_ppsf` statistics vary strictly per training fold with 0 NaNs).

## 3. Quantitative Performance, Threshold Choice & Bayes Ceiling Audit
| Target | Model | 5-Fold CV Performance | Public Leaderboard (`test.csv` public half) |
| :--- | :--- | :--- | :--- |
| **`price_lakh`** | V2 Final Ensemble | Clean-OOF **R² = `0.9052`** · RMSE = `11.93L` · MAE = `8.79L` | **R² = `0.918`** · RMSE = `10.94L` · MAE = `8.39L` |
| **`sold_30d`** | V2 Final Ensemble | OOF **ROC-AUC = `0.7684`** · Gini = `0.5368` · F1 = `0.6924` · Acc = `0.6933` | **ROC-AUC = `0.782`** · F1@0.50 = `0.713` · Acc = `0.708` |
| **Combined Score** | `50 × R² + 50 × Gini` | OOF = `72.10` (Baseline: `60.5`, Target: `66.6`) | **Public LB = `74.1`** (+7.5 above target) |

- **Empirical Residual Ceiling Proof (`src/check_residuals.py`):** Fitting a non-linear Random Forest directly to leftover out-of-fold residuals yields negative OOB $R^2$ on both targets (`-0.0122` on `price_lakh`, `-0.0099` on `sold_30d`), and all 12 localities show zero systematic residual bias—confirming the model has captured virtually all learnable signal up to the dataset's irreducible noise floor (~`11.9%` relative price noise + stochastic closing variance).
- **Prediction Interval:** The app outputs a calibrated **±80% empirical price range** computed from clean 5-fold OOF relative residuals.
- **"Likely to Sell Fast" Badge Threshold:** Calibrated on V2 OOF probabilities to guarantee **≥72% precision** so badged listings reliably close within 30 days without over-promising to sellers, while preserving raw calibrated probabilities for UI display and leaderboard scoring.

## 4. Intended Use & Limitations
- **Intended Use:** Seller-facing pricing guidance, liquidity advisory, and "What-If" sensitivity exploration across the 12 covered Pune residential localities.
- **Out-of-Scope Uses:** Bank mortgage collateral underwriting, stamp-duty/legal valuation, commercial properties, or neighborhoods outside the 12 Pune micro-markets.
- **Limitations:**
  1. **Unobserved Features:** Interior renovation finish, exact carpet vs. super built-up ratio, legal/RERA encumbrances, society maintenance, and seller price negotiation flexibility are not present in the dataset.
  2. **Extreme Tail Uncertainty:** Listings above ₹250L are sparse, producing wider absolute ₹ Lakh error bars.
  3. **Temporal Drift:** Trained on a static historical snapshot; quarterly retraining is required as Pune Metro lines and interest rates evolve.

## 5. Fairness, Geographic Parity & Transparency
- **Subgroup Error Audit:** Per-locality residual analysis (`src/check_residuals.py`, `outputs/evaluation_report.md`) verifies near-zero mean bias across all 12 localities (`-0.55L` to `+0.22L`; Shivajinagar `+1.41L` within 1 SE for `n=153`) and balanced relative error across both affordable suburbs (Undri, Pimpri, Katraj) and premium neighborhoods (Baner, Aundh, Viman Nagar, Shivajinagar).
- **Liquidity Disparity Mitigation:** Rather than discouraging sellers in slower premium markets (`32%–38%` 30-day rate), the app pairs liquidity probabilities with actionable levers (furnishing impact, festive listing windows, and pricing range).
- **No Sensitive Attributes:** Uses strictly physical and neighborhood attributes—no demographic, income, religion, caste, or personal seller/buyer attributes.
- **Explainability:** Every prediction surfaces the **top 3 features moving price most** (in ₹ Lakh) plus live **What-If sliders** (`+100 sq ft`, `+1 BHK`, `+1 km metro`).
