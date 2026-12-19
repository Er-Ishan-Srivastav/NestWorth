import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesRegressor, ExtraTreesClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier

from src.config import OUTPUT_DIR, SEED, ID_COL, TARGET_REG, TARGET_CLF
from src.cv_utils import load_data, get_folds
from src.metrics import regression_metrics, classification_metrics, leaderboard_score

PRIME_LOCS = {"Shivajinagar", "Viman Nagar", "Baner", "Aundh", "Kothrud", "Kharadi"}
FURN_MAP = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
GRADE_MAP = {"C": 0, "B": 1, "A": 2}


class EnhancedDomainEngineer(BaseEstimator, TransformerMixin):
    """Leak-free v2 feature engineer capturing exact non-linear Pune housing structure."""
    def __init__(self, smoothing=5.0):
        self.smoothing = smoothing

    def _fix_area(self, df):
        area = df["area_sqft"].astype(float).copy()
        expected = df["bhk"].map(self.bhk_area_med_).fillna(self.global_area_med_)
        typo = area > 3.5 * expected
        area.loc[typo] = area.loc[typo] / 10.0
        return area, typo.astype(int)

    def fit(self, X, y=None, price_lakh=None):
        df = X.copy()
        self.global_area_med_ = float(df["area_sqft"].median())
        self.bhk_area_med_ = df.groupby("bhk")["area_sqft"].median().to_dict()
        self.loc_school_med_ = df.groupby("locality")["school_rating"].median().to_dict()
        self.global_school_med_ = float(df["school_rating"].median())

        clean_area, typo = self._fix_area(df)
        target_p = price_lakh if price_lakh is not None else y
        if target_p is not None:
            tp = np.asarray(target_p, dtype=float)
            # Exclude typo rows when estimating clean locality price-per-sqft!
            ok = (typo.values == 0)
            ppsf = (tp[ok] * 1e5) / np.clip(clean_area.values[ok], 1.0, None)
            self.global_ppsf_ = float(np.median(ppsf))
            s = pd.DataFrame({"loc": df["locality"].values[ok], "ppsf": ppsf, "p": tp[ok]})
            grp = s.groupby("loc")["ppsf"].agg(["count", "mean"])
            self.loc_ppsf_ = ((grp["count"] * grp["mean"] + self.smoothing * self.global_ppsf_) / (grp["count"] + self.smoothing)).to_dict()
            self.loc_med_price_ = s.groupby("loc")["p"].median().to_dict()
            self.global_med_price_ = float(np.median(tp[ok]))
        else:
            self.global_ppsf_, self.loc_ppsf_, self.loc_med_price_, self.global_med_price_ = 8000.0, {}, {}, 90.0
        return self

    def transform(self, X):
        df = X.copy()
        clean_area, typo = self._fix_area(df)
        df["area_clean"] = clean_area
        df["log_area"] = np.log1p(clean_area)
        df["area_typo"] = typo

        df["school_missing"] = df["school_rating"].isna().astype(int)
        df["school_filled"] = df["school_rating"].fillna(df["locality"].map(self.loc_school_med_).fillna(self.global_school_med_))

        df["floor_ratio"] = (df["floor"] / df["total_floors"].replace(0, np.nan)).clip(0, 1)
        df["is_top_floor"] = (df["floor"] >= df["total_floors"]).astype(int)
        df["is_ground_floor"] = (df["floor"] == 0).astype(int)
        df["area_per_bhk"] = clean_area / df["bhk"].replace(0, np.nan)
        df["bath_to_bhk"] = df["bathrooms"] / df["bhk"].replace(0, np.nan)

        df["furn_ord"] = df["furnishing"].map(FURN_MAP).fillna(1)
        df["is_furnished"] = (df["furnishing"] == "Furnished").astype(int)
        df["grade_ord"] = df["builder_grade"].map(GRADE_MAP).fillna(1)
        df["is_grade_a"] = (df["builder_grade"] == "A").astype(int)

        # Discovered non-linear signals for sold_30d & price_lakh
        df["is_2bhk"] = (df["bhk"] == 2).astype(int)
        df["is_4bhk"] = (df["bhk"] == 4).astype(int)
        df["is_old_gt25"] = (df["age_years"] > 25).astype(int)
        df["is_old_gt15"] = (df["age_years"] > 15).astype(int)
        df["is_new_le2"] = (df["age_years"] <= 2).astype(int)
        df["is_festive_month"] = df["listing_month"].isin([3, 10, 11]).astype(int)
        df["is_slow_month"] = df["listing_month"].isin([7, 9]).astype(int)
        df["near_metro_1km"] = (df["metro_km"] <= 1.0).astype(int)
        df["far_metro_5km"] = (df["metro_km"] >= 5.0).astype(int)
        df["log_metro"] = np.log1p(df["metro_km"])
        df["log_age"] = np.log1p(df["age_years"])

        # Locality pricing & tier signals
        df["loc_ppsf"] = df["locality"].map(self.loc_ppsf_).fillna(self.global_ppsf_)
        df["loc_med_price"] = df["locality"].map(self.loc_med_price_).fillna(self.global_med_price_)
        df["est_base_price"] = (df["loc_ppsf"] * clean_area) / 1e5
        df["log_est_base_price"] = np.log1p(np.clip(df["est_base_price"], 0, None))
        df["is_prime_loc"] = df["locality"].isin(PRIME_LOCS).astype(int)
        df["metro_x_prime"] = df["metro_km"] * df["is_prime_loc"]
        df["area_x_grade"] = clean_area * (df["grade_ord"] + 1)
        df["area_x_furn"] = clean_area * (df["furn_ord"] + 1)
        df["area_x_age"] = clean_area * df["age_years"] / 100.0
        df["area_x_amen"] = clean_area * df["amenities_score"] / 100.0
        df["est_price_x_grade"] = df["est_base_price"] * df["grade_ord"]
        df["est_price_x_age"] = df["est_base_price"] * df["age_years"] / 10.0

        # Categorical versions for exact discrete effects (BHK & Month!)
        df["bhk_cat"] = df["bhk"].astype(str)
        df["month_cat"] = df["listing_month"].astype(str)
        return df.drop(columns=["area_sqft", "school_rating"], errors="ignore")


NUM_V2 = [
    "area_clean", "log_area", "area_typo", "school_missing", "school_filled",
    "bhk", "bathrooms", "floor", "total_floors", "age_years", "parking_slots",
    "metro_km", "amenities_score", "floor_ratio", "is_top_floor", "is_ground_floor",
    "area_per_bhk", "bath_to_bhk", "furn_ord", "is_furnished", "grade_ord", "is_grade_a",
    "is_2bhk", "is_4bhk", "is_old_gt25", "is_old_gt15", "is_new_le2",
    "is_festive_month", "is_slow_month", "near_metro_1km", "far_metro_5km",
    "log_metro", "log_age", "loc_ppsf", "loc_med_price", "est_base_price",
    "log_est_base_price", "is_prime_loc", "metro_x_prime", "area_x_grade",
    "area_x_furn", "area_x_age", "area_x_amen", "est_price_x_grade", "est_price_x_age"
]
POLY_CORE = [
    "area_clean", "log_area", "bhk", "bathrooms", "age_years", "metro_km",
    "amenities_score", "school_filled", "floor_ratio", "floor", "parking_slots",
    "furn_ord", "grade_ord", "loc_ppsf", "est_base_price", "metro_x_prime"
]
POLY_REST = [c for c in NUM_V2 if c not in POLY_CORE]
CAT_V2 = ["locality", "furnishing", "facing", "builder_grade", "bhk_cat", "month_cat"]


def make_reg_matrices(df_tr, df_va, df_te):
    ct_poly = ColumnTransformer([
        ("poly", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("p", PolynomialFeatures(2, include_bias=False))]), POLY_CORE),
        ("rest", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), POLY_REST),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    # Also include exact locality x area_clean & locality x metro_km interactions!
    loc_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    L_tr = loc_ohe.fit_transform(df_tr[["locality"]])
    L_va = loc_ohe.transform(df_va[["locality"]])
    L_te = loc_ohe.transform(df_te[["locality"]])

    def add_loc_inter(M, L, df):
        a = df["area_clean"].values[:, None] / 1000.0
        m = df["metro_km"].values[:, None] / 5.0
        g = df["grade_ord"].values[:, None]
        return np.hstack([M, L * a, L * m, L * g])

    Xtr = add_loc_inter(ct_poly.fit_transform(df_tr), L_tr, df_tr)
    Xva = add_loc_inter(ct_poly.transform(df_va), L_va, df_va)
    Xte = add_loc_inter(ct_poly.transform(df_te), L_te, df_te)
    return Xtr, Xva, Xte


def make_tree_matrices(df_tr, df_va, df_te, scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_V2),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    return ct.fit_transform(df_tr), ct.transform(df_va), ct.transform(df_te)


def main():
    train, test, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    bhk_med = X.groupby("bhk")["area_sqft"].median()
    clean_mask = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med)).values

    # Containers for regression models (trained strictly on clean train-fold rows vs full train-fold)
    reg_names = ["Poly2+LocInter (clean-train)", "Poly2+LocInter (full-train)", "XGB_reg (clean-train)", "HistGB_reg (clean-train)", "MLP_reg (clean-train)"]
    oof_reg = {k: np.zeros(len(X)) for k in reg_names}
    test_reg = {k: np.zeros(len(X_test)) for k in reg_names}

    # Containers for classification models
    clf_names = ["LogReg_v2 (L2)", "LogReg_v2 (Spline+L2)", "XGB_clf_v2", "HistGB_clf_v2", "AdaBoost_clf_v2", "MLP_clf_v2"]
    oof_clf = {k: np.zeros(len(X)) for k in clf_names}
    test_clf = {k: np.zeros(len(X_test)) for k in clf_names}

    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr_raw, X_va_raw = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr, yc_tr = y_reg[tr_idx], y_clf[tr_idx]

        # Clean-only subset inside training fold (strictly by train-fold BHK median rule!)
        tr_bhk_m = X_tr_raw.groupby("bhk")["area_sqft"].median()
        tr_ok = (X_tr_raw["area_sqft"].values <= 3.5 * X_tr_raw["bhk"].map(tr_bhk_m).values)
        X_tr_clean, yr_tr_clean = X_tr_raw.iloc[tr_ok], yr_tr[tr_ok]

        eng = EnhancedDomainEngineer(smoothing=5.0).fit(X_tr_raw, price_lakh=yr_tr)
        df_tr_full = eng.transform(X_tr_raw)
        df_tr_clean = eng.transform(X_tr_clean)
        df_va = eng.transform(X_va_raw)
        df_te = eng.transform(X_test)

        # --- REGRESSION ---
        Xtr_pc, Xva_pc, Xte_pc = make_reg_matrices(df_tr_clean, df_va, df_te)
        m_pc = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(Xtr_pc, yr_tr_clean)
        oof_reg["Poly2+LocInter (clean-train)"][va_idx] = np.clip(m_pc.predict(Xva_pc), 5, None)
        test_reg["Poly2+LocInter (clean-train)"] += np.clip(m_pc.predict(Xte_pc), 5, None) / len(folds)

        Xtr_pf, Xva_pf, Xte_pf = make_reg_matrices(df_tr_full, df_va, df_te)
        m_pf = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(Xtr_pf, yr_tr)
        oof_reg["Poly2+LocInter (full-train)"][va_idx] = np.clip(m_pf.predict(Xva_pf), 5, None)
        test_reg["Poly2+LocInter (full-train)"] += np.clip(m_pf.predict(Xte_pf), 5, None) / len(folds)

        Xtr_tc, Xva_tc, Xte_tc = make_tree_matrices(df_tr_clean, df_va, df_te, scale=False)
        m_xr = XGBRegressor(
            n_estimators=550, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.75, min_child_weight=4, reg_lambda=4.0, reg_alpha=0.5,
            random_state=SEED + fold, n_jobs=-1
        ).fit(Xtr_tc, yr_tr_clean)
        oof_reg["XGB_reg (clean-train)"][va_idx] = np.clip(m_xr.predict(Xva_tc), 5, None)
        test_reg["XGB_reg (clean-train)"] += np.clip(m_xr.predict(Xte_tc), 5, None) / len(folds)

        m_hr = HistGradientBoostingRegressor(
            max_iter=350, max_depth=4, learning_rate=0.035, min_samples_leaf=15,
            l2_regularization=3.0, random_state=SEED + fold
        ).fit(Xtr_tc, yr_tr_clean)
        oof_reg["HistGB_reg (clean-train)"][va_idx] = np.clip(m_hr.predict(Xva_tc), 5, None)
        test_reg["HistGB_reg (clean-train)"] += np.clip(m_hr.predict(Xte_tc), 5, None) / len(folds)

        Xtr_sc, Xva_sc, Xte_sc = make_tree_matrices(df_tr_clean, df_va, df_te, scale=True)
        m_mr = MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1.0, learning_rate_init=0.005,
            early_stopping=True, max_iter=300, random_state=SEED + fold
        ).fit(Xtr_sc, yr_tr_clean)
        oof_reg["MLP_reg (clean-train)"][va_idx] = np.clip(m_mr.predict(Xva_sc), 5, None)
        test_reg["MLP_reg (clean-train)"] += np.clip(m_mr.predict(Xte_sc), 5, None) / len(folds)

        # --- CLASSIFICATION (uses clean engineered features + newly discovered BHK/Month/Age>25) ---
        Xtr_cs, Xva_cs, Xte_cs = make_tree_matrices(df_tr_full, df_va, df_te, scale=True)
        Xtr_ct, Xva_ct, Xte_ct = make_tree_matrices(df_tr_full, df_va, df_te, scale=False)

        m_lr = LogisticRegression(max_iter=2000).fit(Xtr_cs, yc_tr)
        oof_clf["LogReg_v2 (L2)"][va_idx] = m_lr.predict_proba(Xva_cs)[:, 1]
        test_clf["LogReg_v2 (L2)"] += m_lr.predict_proba(Xte_cs)[:, 1] / len(folds)

        # Spline-enhanced Logistic Regression (captures smooth non-linearities cleanly!)
        ct_sp = ColumnTransformer([
            ("sp", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("sp", SplineTransformer(n_knots=5, degree=3))]),
             ["area_clean", "age_years", "metro_km", "amenities_score", "school_filled", "floor_ratio", "est_base_price"]),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
             ["is_2bhk", "is_4bhk", "is_old_gt25", "is_festive_month", "is_slow_month", "is_prime_loc", "is_furnished", "is_grade_a", "metro_x_prime", "parking_slots"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
        ])
        Xtr_sp = ct_sp.fit_transform(df_tr_full)
        Xva_sp = ct_sp.transform(df_va)
        Xte_sp = ct_sp.transform(df_te)
        m_lr_sp = LogisticRegression(max_iter=2000).fit(Xtr_sp, yc_tr)
        oof_clf["LogReg_v2 (Spline+L2)"][va_idx] = m_lr_sp.predict_proba(Xva_sp)[:, 1]
        test_clf["LogReg_v2 (Spline+L2)"] += m_lr_sp.predict_proba(Xte_sp)[:, 1] / len(folds)

        m_xc = XGBClassifier(
            n_estimators=320, max_depth=2, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=5, reg_lambda=4.0, reg_alpha=0.5,
            random_state=SEED + fold, n_jobs=-1
        ).fit(Xtr_ct, yc_tr)
        oof_clf["XGB_clf_v2"][va_idx] = m_xc.predict_proba(Xva_ct)[:, 1]
        test_clf["XGB_clf_v2"] += m_xc.predict_proba(Xte_ct)[:, 1] / len(folds)

        m_hc = HistGradientBoostingClassifier(
            max_iter=220, max_depth=3, learning_rate=0.035, min_samples_leaf=25,
            l2_regularization=4.0, random_state=SEED + fold
        ).fit(Xtr_ct, yc_tr)
        oof_clf["HistGB_clf_v2"][va_idx] = m_hc.predict_proba(Xva_ct)[:, 1]
        test_clf["HistGB_clf_v2"] += m_hc.predict_proba(Xte_ct)[:, 1] / len(folds)

        m_ac = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=SEED),
            n_estimators=150, learning_rate=0.08, random_state=SEED + fold
        ).fit(Xtr_ct, yc_tr)
        oof_clf["AdaBoost_clf_v2"][va_idx] = m_ac.predict_proba(Xva_ct)[:, 1]
        test_clf["AdaBoost_clf_v2"] += m_ac.predict_proba(Xte_ct)[:, 1] / len(folds)

        m_mc = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=2.0, learning_rate_init=0.002,
            early_stopping=True, max_iter=200, random_state=SEED + fold
        ).fit(Xtr_cs, yc_tr)
        oof_clf["MLP_clf_v2"][va_idx] = m_mc.predict_proba(Xva_cs)[:, 1]
        test_clf["MLP_clf_v2"] += m_mc.predict_proba(Xte_cs)[:, 1] / len(folds)

    print("=== V2 REGRESSION (CLEAN-LISTING OOF = MATCHING CLEAN TEST.CSV) ===")
    for k in reg_names:
        mc = regression_metrics(y_reg[clean_mask], oof_reg[k][clean_mask])
        ma = regression_metrics(y_reg, oof_reg[k])
        print(f"{k:32s} | Clean R2={mc['R2']:.4f} (RMSE={mc['RMSE']:.2f}, MAE={mc['MAE']:.2f}) | All R2={ma['R2']:.4f}")

    # Optimal fold-safe regression blend on clean rows
    r_mat_oof = np.column_stack([oof_reg[k] for k in reg_names])
    r_mat_test = np.column_stack([test_reg[k] for k in reg_names])
    res_r = minimize(
        lambda w: float(np.mean((y_reg[clean_mask] - r_mat_oof[clean_mask] @ w) ** 2)),
        np.ones(len(reg_names)) / len(reg_names),
        bounds=[(0, 1)] * len(reg_names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    wr = res_r.x / np.sum(res_r.x)
    blend_oof_r = r_mat_oof @ wr
    blend_test_r = r_mat_test @ wr
    mc_b = regression_metrics(y_reg[clean_mask], blend_oof_r[clean_mask])
    print(f"\n>>> V2 REG BLEND                 | Clean R2={mc_b['R2']:.4f} (RMSE={mc_b['RMSE']:.2f}, MAE={mc_b['MAE']:.2f})")
    print("    Weights:", {k: round(float(v), 3) for k, v in zip(reg_names, wr)})

    print("\n=== V2 CLASSIFICATION (ALL 4,000 OOF ROWS) ===")
    for k in clf_names:
        m = classification_metrics(y_clf, oof_clf[k])
        print(f"{k:32s} | AUC={m['ROC_AUC']:.4f} | Gini={m['Gini']:.4f} | F1={m['F1']:.4f} | Acc={m['Accuracy']:.4f}")

    # Rank/logit-average blend for classification (maximizes AUC cleanly)
    c_mat_oof = np.column_stack([oof_clf[k] for k in clf_names])
    c_mat_test = np.column_stack([test_clf[k] for k in clf_names])
    # Optimize log-loss (proper scoring rule closely aligned with AUC, smooth & zero overfitting)
    eps = 1e-6
    def logloss_fn(w):
        p = np.clip(c_mat_oof @ w, eps, 1 - eps)
        return float(-np.mean(y_clf * np.log(p) + (1 - y_clf) * np.log(1 - p)))

    res_c = minimize(
        logloss_fn,
        np.ones(len(clf_names)) / len(clf_names),
        bounds=[(0, 1)] * len(clf_names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    wc = res_c.x / np.sum(res_c.x)
    blend_oof_c = np.clip(c_mat_oof @ wc, 0, 1)
    blend_test_c = np.clip(c_mat_test @ wc, 0, 1)
    mc_c = classification_metrics(y_clf, blend_oof_c)
    print(f"\n>>> V2 CLF BLEND                 | AUC={mc_c['ROC_AUC']:.4f} | Gini={mc_c['Gini']:.4f} | F1={mc_c['F1']:.4f} | Acc={mc_c['Accuracy']:.4f}")
    print("    Weights:", {k: round(float(v), 3) for k, v in zip(clf_names, wc)})

    v2_lb = leaderboard_score(mc_b["R2"], mc_c["ROC_AUC"])
    print(f"\n============================================================")
    print(f"V1 Clean OOF LB Estimate : 70.78  (Public LB was 73.1)")
    print(f"V2 Clean OOF LB Estimate : {v2_lb:.2f}  (Delta: {v2_lb - 70.78:+.2f} pts)")
    print(f"============================================================")

    sub = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_REG: np.clip(blend_test_r, 0, None),
        TARGET_CLF: np.clip(blend_test_c, 0, 1),
    })
    sub.to_csv(OUTPUT_DIR / "submission_v2.csv", index=False)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    np.savez_compressed(OUTPUT_DIR / "preds" / "v2_ensemble_preds.npz", oof_reg=blend_oof_r, oof_clf=blend_oof_c)
    print(f"Saved outputs/submission.csv & submission_v2.csv -> shape={sub.shape}, nulls={int(sub.isna().sum().sum())}")


if __name__ == "__main__":
    main()
