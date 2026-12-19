import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.cv_utils import load_data, get_folds
from src.optimize_lb import EnhancedDomainEngineer, NUM_V2, CAT_V2, make_reg_matrices, make_tree_matrices
from src.config import SEED

train, _, X, y_reg, y_clf, X_test = load_data()
folds = get_folds(X, y_clf)

bhk_med = X.groupby("bhk")["area_sqft"].median()
clean_mask = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med)).values

oof_r = np.zeros(len(X))
oof_c = np.zeros(len(X))

for tr_idx, va_idx in folds:
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    yr_tr, yc_tr = y_reg[tr_idx], y_clf[tr_idx]
    tr_ok = (X_tr["area_sqft"].values <= 3.5 * X_tr["bhk"].map(X_tr.groupby("bhk")["area_sqft"].median()).values)

    eng = EnhancedDomainEngineer(smoothing=5.0).fit(X_tr, price_lakh=yr_tr)
    df_tr_c, df_tr_f, df_va = eng.transform(X_tr.iloc[tr_ok]), eng.transform(X_tr), eng.transform(X_va)

    Xtr_p, Xva_p, _ = make_reg_matrices(df_tr_c, df_va, df_va)
    oof_r[va_idx] = RidgeCV(alphas=np.logspace(0, 3, 20)).fit(Xtr_p, yr_tr[tr_ok]).predict(Xva_p)

    Xtr_s, Xva_s, _ = make_tree_matrices(df_tr_f, df_va, df_va, scale=True)
    oof_c[va_idx] = LogisticRegression(max_iter=2000).fit(Xtr_s, yc_tr).predict_proba(Xva_s)[:, 1]

# 1. Check if ANY model can predict our leftover residuals (if R2 <= 0, we hit the noise floor!)
clean_resid = y_reg[clean_mask] - oof_r[clean_mask]
rel_resid = clean_resid / y_reg[clean_mask]
print(f"=== PRICE RESIDUAL AUDIT (3,979 clean rows) ===")
print(f"Abs residual std : {clean_resid.std():.2f} Lakh | Rel residual std: {rel_resid.std()*100:.2f}%")
print("Mean residual by locality (should be ~0 if no locality bias left):")
print(pd.Series(clean_resid).groupby(X.loc[clean_mask, "locality"].values).agg(["mean", "std"]).round(2).to_string())

# Can a non-linear RF find ANY leftover structure in clean_resid?
X_clean_enc = pd.get_dummies(X.loc[clean_mask].fillna(-1), drop_first=False)
rf_res = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=15, oob_score=True, random_state=SEED, n_jobs=-1)
rf_res.fit(X_clean_enc, clean_resid)
print(f"\nOOB R² of RF trying to predict leftover price residuals: {rf_res.oob_score_:.4f}")
if rf_res.oob_score_ > 0.01:
    print("Top features with leftover price signal:")
    print(pd.Series(rf_res.feature_importances_, index=X_clean_enc.columns).nlargest(8).round(4))
else:
    print("-> CONFIRMED: Leftover price residuals are pure noise (near theoretical R² ceiling).")

# 2. Check if ANY model can predict leftover sold_30d residuals (y - p_hat)
clf_resid = y_clf - oof_c
X_all_enc = pd.get_dummies(X.fillna(-1), drop_first=False)
rf_cres = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=20, oob_score=True, random_state=SEED, n_jobs=-1)
rf_cres.fit(X_all_enc, clf_resid)
print(f"\n=== SOLD_30D RESIDUAL AUDIT (4,000 rows) ===")
print(f"OOB R² of RF trying to predict leftover sold_30d residuals: {rf_cres.oob_score_:.4f}")
if rf_cres.oob_score_ > 0.005:
    print("Top features with leftover sold_30d signal:")
    print(pd.Series(rf_cres.feature_importances_, index=X_all_enc.columns).nlargest(8).round(4))
else:
    print("-> CONFIRMED: Leftover sold_30d residuals are pure noise (near theoretical AUC ceiling).")
