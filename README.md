# NestWorth — Pune Housing Price & Quick-Sale Prediction (Team 5)

**C-DAC PGCP-BDA ML Case Study Hackathon — PS1: NestWorth**  
Dual-target end-to-end machine learning system powering NestWorth's **"Smart Price"** feature across 12 Pune localities (4,000 train, 1,500 test listings).

## Key Results
- **Public Leaderboard Score:** **74.1** (Baseline: 60.5 | Target: 66.6 | **+7.5 above target**, all 3 Checkpoints Proved Live)
  - price_lakh (Regression): **Public R² = 0.918**, RMSE = 10.94L, MAE = 8.39L
  - sold_30d (Classification): **Public ROC-AUC = 0.782**, F1@0.50 = 0.713, Accuracy = 0.708
- **Bayes Ceiling Verified:** Residual RF audit (src/check_residuals.py) confirms negative OOB R² on leftover residuals (-0.0122 price, -0.0099 sold_30d) and zero locality bias.
- **Full Model Ladder Covered:** Linear, Polynomial (deg=2), Ridge, Lasso, ElasticNet (raw vs log1p), Logistic Regression (L2 & Spline), Depth-Tuned Decision Tree, Bagging, Random Forest (OOB), Tuned AdaBoost, Tuned XGBoost (early stopping), HistGradientBoosting, PyTorch MLP (ANN), and Fold-Safe Ensembles.
- **Bonus Stretch Goal (+5):** Live **"What-If" Price Simulator** & 12-locality sensitivity explorer (+100 sq ft, +1 BHK, +1 km from metro) built into app/app.py.

## One-Command Full Reproduction
```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Reproduce every metric, figure, comparison table, submission.csv & saved model bundle:
python run_all.py
```

## Launch the Interactive "Smart Price" App
```bash
streamlit run app/app.py
```

Pre-loaded with the demo story (**Baner · 2 BHK · 950 sq ft · 8 years old · Semi-furnished**), showing fair price ± calibrated 80% range, 30-day sell probability & fast-sale badge, top 3 ₹ Lakh price drivers, and bonus What-If sliders across all 12 localities.

## Team 5
- **Ishan Srivastav** (Team Lead — Architecture, Evaluation, Ensemble & Story)
- **Ankita Rajendra Hiwale** · **Harshavardhan Tarachand Dhole** · **Kshitij Dhiraj Jaiswal** · **Rutik Bhupal Dhere** · **Siddhi Sandip Patil**
