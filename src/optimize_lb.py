import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier

from src.config import OUTPUT_DIR, SEED, ID_COL, TARGET_REG, TARGET_CLF
from src.cv_utils import load_data, get_folds, RESULTS_DIR, PREDS_DIR
from src.metrics import regression_metrics, classification_metrics, leaderboard_score

PRIME_LOCS = {"Shivajinagar", "Viman Nagar", "Baner", "Aundh", "Kothrud", "Kharadi"}
FURN_MAP = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
GRADE_MAP = {"C": 0, "B": 1, "A": 2}


class EnhancedDomainEngineer(BaseEstimator, TransformerMixin):
    """Leak-free V2 feature engineer fitted strictly inside each training fold."""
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


def make_spline_matrices(df_tr, df_va, df_te):
    ct_sp = ColumnTransformer([
        ("sp", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sp", SplineTransformer(n_knots=5, degree=3)),
        ]), ["area_clean", "age_years", "metro_km", "amenities_score", "school_filled", "floor_ratio", "est_base_price"]),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), ["is_2bhk", "is_4bhk", "is_old_gt25", "is_festive_month", "is_slow_month",
             "is_prime_loc", "is_furnished", "is_grade_a", "metro_x_prime", "parking_slots"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])
    return ct_sp.fit_transform(df_tr), ct_sp.transform(df_va), ct_sp.transform(df_te)


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    margin = (z * np.sqrt((p * (1 - p) + (z ** 2) / (4 * n)) / n)) / denom
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def main():
    train, test, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    bhk_med = X.groupby("bhk")["area_sqft"].median()
    clean_mask = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med)).values

    reg_names = [
        "Poly2+LocInter (clean-train)",
        "Poly2+LocInter (full-train)",
        "XGB_reg (clean-train)",
        "HistGB_reg (clean-train)",
        "MLP_reg (clean-train)",
    ]
    oof_reg = {k: np.zeros(len(X)) for k in reg_names}
    test_reg = {k: np.zeros(len(X_test)) for k in reg_names}

    clf_names = [
        "LogReg_v2 (L2)",
        "LogReg_v2 (Spline+L2)",
        "XGB_clf_v2",
        "HistGB_clf_v2",
        "AdaBoost_clf_v2",
        "MLP_clf_v2",
    ]
    oof_clf = {k: np.zeros(len(X)) for k in clf_names}
    test_clf = {k: np.zeros(len(X_test)) for k in clf_names}

    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr_raw, X_va_raw = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr, yc_tr = y_reg[tr_idx], y_clf[tr_idx]

        tr_bhk_m = X_tr_raw.groupby("bhk")["area_sqft"].median()
        tr_ok = (X_tr_raw["area_sqft"].values <= 3.5 * X_tr_raw["bhk"].map(tr_bhk_m).values)
        X_tr_clean, yr_tr_clean = X_tr_raw.iloc[tr_ok], yr_tr[tr_ok]

        eng = EnhancedDomainEngineer(smoothing=5.0).fit(X_tr_raw, price_lakh=yr_tr)
        df_tr_full = eng.transform(X_tr_raw)
        df_tr_clean = eng.transform(X_tr_clean)
        df_va = eng.transform(X_va_raw)
        df_te = eng.transform(X_test)

        # --- BASE REGRESSION MODELS ---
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

        # --- BASE CLASSIFICATION MODELS ---
        Xtr_cs, Xva_cs, Xte_cs = make_tree_matrices(df_tr_full, df_va, df_te, scale=True)
        Xtr_ct, Xva_ct, Xte_ct = make_tree_matrices(df_tr_full, df_va, df_te, scale=False)
        Xtr_sp, Xva_sp, Xte_sp = make_spline_matrices(df_tr_full, df_va, df_te)

        m_lr = LogisticRegression(max_iter=2000).fit(Xtr_cs, yc_tr)
        oof_clf["LogReg_v2 (L2)"][va_idx] = m_lr.predict_proba(Xva_cs)[:, 1]
        test_clf["LogReg_v2 (L2)"] += m_lr.predict_proba(Xte_cs)[:, 1] / len(folds)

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

    # =========================================================================
    # NESTED / CROSS-FITTED ENSEMBLE WEIGHTS, THRESHOLD & INTERVAL CALIBRATION
    # Weights, thresholds, and 80% quantiles are fitted strictly on inner 4 folds
    # and evaluated on the untouched outer fold (eliminating OOF selection optimism).
    # =========================================================================
    r_mat_oof = np.column_stack([oof_reg[k] for k in reg_names])
    r_mat_test = np.column_stack([test_reg[k] for k in reg_names])
    c_mat_oof = np.column_stack([oof_clf[k] for k in clf_names])
    c_mat_test = np.column_stack([test_clf[k] for k in clf_names])

    nested_oof_r = np.zeros(len(X))
    nested_test_r = np.zeros(len(X_test))
    nested_oof_c = np.zeros(len(X))
    nested_test_c = np.zeros(len(X_test))

    fold_reg_weights, fold_clf_weights = [], []
    fold_reg_clean_metrics, fold_clf_metrics = [], []
    fold_thresholds, fold_q80s = [], []

    untouched_badge_pred = np.zeros(len(X), dtype=int)
    untouched_covered = np.zeros(len(X), dtype=bool)
    eps = 1e-6

    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        tr_clean = tr_idx[clean_mask[tr_idx]]
        va_clean = va_idx[clean_mask[va_idx]]

        # 1. Fit regression ensemble weights strictly on inner training partition
        res_r = minimize(
            lambda w: float(np.mean((y_reg[tr_clean] - r_mat_oof[tr_clean] @ w) ** 2)),
            np.ones(len(reg_names)) / len(reg_names),
            bounds=[(0.0, 1.0)] * len(reg_names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        wr = res_r.x / np.sum(res_r.x)
        fold_reg_weights.append(wr)

        pred_tr_r = np.clip(r_mat_oof[tr_clean] @ wr, 5.0, None)
        pred_va_r = np.clip(r_mat_oof[va_idx] @ wr, 5.0, None)
        nested_oof_r[va_idx] = pred_va_r
        nested_test_r += np.clip(r_mat_test @ wr, 5.0, None) / len(folds)
        fold_reg_clean_metrics.append(regression_metrics(y_reg[va_clean], nested_oof_r[va_clean]))

        # 2. Fit empirical 80% relative interval strictly on inner training partition, evaluate on untouched outer fold
        rel_err_tr = np.abs(y_reg[tr_clean] - pred_tr_r) / np.clip(pred_tr_r, 1.0, None)
        q80_f = float(np.percentile(rel_err_tr, 80))
        fold_q80s.append(q80_f)
        va_rel_err = np.abs(y_reg[va_idx] - pred_va_r) / np.clip(pred_va_r, 1.0, None)
        untouched_covered[va_idx] = va_rel_err <= q80_f

        # 3. Fit classification ensemble weights strictly on inner training partition (log-loss)
        def logloss_inner(w):
            p = np.clip(c_mat_oof[tr_idx] @ w, eps, 1 - eps)
            return float(-np.mean(y_clf[tr_idx] * np.log(p) + (1 - y_clf[tr_idx]) * np.log(1 - p)))

        res_c = minimize(
            logloss_inner,
            np.ones(len(clf_names)) / len(clf_names),
            bounds=[(0.0, 1.0)] * len(clf_names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        wc = res_c.x / np.sum(res_c.x)
        fold_clf_weights.append(wc)

        prob_tr_c = np.clip(c_mat_oof[tr_idx] @ wc, 0.0, 1.0)
        prob_va_c = np.clip(c_mat_oof[va_idx] @ wc, 0.0, 1.0)
        nested_oof_c[va_idx] = prob_va_c
        nested_test_c += np.clip(c_mat_test @ wc, 0.0, 1.0) / len(folds)
        fold_clf_metrics.append(classification_metrics(y_clf[va_idx], prob_va_c))

        # 4. Select business threshold (>=72% precision) on inner partition, apply to untouched outer fold
        th_f = 0.56
        for t in np.linspace(0.45, 0.72, 55):
            if classification_metrics(y_clf[tr_idx], prob_tr_c, threshold=float(t))["Precision"] >= 0.72:
                th_f = round(float(t), 3)
                break
        fold_thresholds.append(th_f)
        untouched_badge_pred[va_idx] = (prob_va_c >= th_f).astype(int)

    # Summarize cross-fitted weights & metrics
    mean_wr = np.mean(fold_reg_weights, axis=0)
    mean_wr = mean_wr / np.sum(mean_wr)
    mean_wc = np.mean(fold_clf_weights, axis=0)
    mean_wc = mean_wc / np.sum(mean_wc)
    mean_q80 = float(np.mean(fold_q80s))
    mean_th = round(float(np.mean(fold_thresholds)), 3)

    reg_w_map = {k: round(float(v), 4) for k, v in zip(reg_names, mean_wr)}
    clf_w_map = {k: round(float(v), 4) for k, v in zip(clf_names, mean_wc)}

    nested_reg_clean_oof = regression_metrics(y_reg[clean_mask], nested_oof_r[clean_mask])
    nested_clf_oof = classification_metrics(y_clf, nested_oof_c)
    nested_lb = leaderboard_score(nested_reg_clean_oof["R2"], nested_clf_oof["ROC_AUC"])

    # Untouched-fold threshold operating performance + 95% Wilson CIs
    tn, fp, fn, tp = confusion_matrix(y_clf, untouched_badge_pred).ravel()
    op_prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    op_rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    op_acc = float((tp + tn) / len(y_clf))
    op_f1 = float(2 * op_prec * op_rec / (op_prec + op_rec)) if (op_prec + op_rec) else 0.0
    prec_ci = wilson_ci(tp, tp + fp)
    rec_ci = wilson_ci(tp, tp + fn)

    # Untouched-fold empirical 80% interval coverage (overall + per locality)
    clean_cov = untouched_covered[clean_mask]
    overall_cov = float(clean_cov.mean())
    overall_cov_ci = wilson_ci(int(clean_cov.sum()), int(clean_cov.size))
    cov_by_loc = {}
    clean_locs = X.loc[clean_mask, "locality"].values
    for loc in sorted(X["locality"].unique()):
        m_loc = clean_locs == loc
        c_loc = clean_cov[m_loc]
        ci_l, ci_u = wilson_ci(int(c_loc.sum()), int(c_loc.size))
        cov_by_loc[loc] = {
            "n_clean": int(c_loc.size),
            "coverage": round(float(c_loc.mean()), 4),
            "ci_95_low": round(ci_l, 4),
            "ci_95_high": round(ci_u, 4),
        }

    # Print crisp audit summary
    print("=== V2 BASE MODELS (5-FOLD OOF) ===")
    for k in reg_names:
        mc = regression_metrics(y_reg[clean_mask], oof_reg[k][clean_mask])
        print(f"  {k:32s} | Clean R2={mc['R2']:.4f} | RMSE={mc['RMSE']:.2f} | MAE={mc['MAE']:.2f}")
    for k in clf_names:
        m = classification_metrics(y_clf, oof_clf[k])
        print(f"  {k:32s} | AUC={m['ROC_AUC']:.4f} | Gini={m['Gini']:.4f} | F1={m['F1']:.4f} | Acc={m['Accuracy']:.4f}")

    def mean_std(mlist, key):
        vals = [m[key] for m in mlist]
        return float(np.mean(vals)), float(np.std(vals))

    r2_m, r2_s = mean_std(fold_reg_clean_metrics, "R2")
    rmse_m, rmse_s = mean_std(fold_reg_clean_metrics, "RMSE")
    mae_m, mae_s = mean_std(fold_reg_clean_metrics, "MAE")
    mape_m, mape_s = mean_std(fold_reg_clean_metrics, "MAPE")

    auc_m, auc_s = mean_std(fold_clf_metrics, "ROC_AUC")
    gini_m, gini_s = mean_std(fold_clf_metrics, "Gini")
    f1_m, f1_s = mean_std(fold_clf_metrics, "F1")
    acc_m, acc_s = mean_std(fold_clf_metrics, "Accuracy")
    prec_m, prec_s = mean_std(fold_clf_metrics, "Precision")
    rec_m, rec_s = mean_std(fold_clf_metrics, "Recall")

    print("\n=== V2 NESTED / CROSS-FITTED OOF ENSEMBLE PERFORMANCE (ZERO SELECTION OPTIMISM) ===")
    print(f"  Nested Clean Reg : R2={r2_m:.4f} ± {r2_s:.4f} | RMSE={rmse_m:.2f} ± {rmse_s:.2f} | MAE={mae_m:.2f} ± {mae_s:.2f} | MAPE={mape_m:.2f}%")
    print(f"  Nested Clf       : AUC={auc_m:.4f} ± {auc_s:.4f} | Gini={gini_m:.4f} ± {gini_s:.4f} | F1@0.50={f1_m:.4f} | Acc={acc_m:.4f}")
    print(f"  Nested OOF LB    : {nested_lb:.2f}")
    print(f"  Mean Reg Weights : {reg_w_map}")
    print(f"  Mean Clf Weights : {clf_w_map}")
    print("\n=== UNTOUCHED-FOLD THRESHOLD & INTERVAL CALIBRATION AUDIT ===")
    print(f"  Inner-selected thresholds per fold : {fold_thresholds} (mean={mean_th:.3f})")
    print(f"  Untouched-fold Operating Precision : {op_prec:.4f} (95% CI: [{prec_ci[0]:.4f}, {prec_ci[1]:.4f}])")
    print(f"  Untouched-fold Operating Recall    : {op_rec:.4f} (95% CI: [{rec_ci[0]:.4f}, {rec_ci[1]:.4f}]) | F1={op_f1:.4f} | Acc={op_acc:.4f}")
    print(f"  Inner-selected 80% rel band / fold : {[round(x*100, 2) for x in fold_q80s]}% (mean=±{mean_q80*100:.2f}%)")
    print(f"  Untouched-fold Overall Coverage    : {overall_cov*100:.2f}% (95% CI: [{overall_cov_ci[0]*100:.2f}%, {overall_cov_ci[1]*100:.2f}%])")

    # Save single source of truth JSON + nested OOF predictions + submission.csv
    audit_payload = {
        "reg_model_names": reg_names,
        "clf_model_names": clf_names,
        "reg_weights": reg_w_map,
        "clf_weights": clf_w_map,
        "fold_reg_weights": [[round(float(x), 4) for x in w] for w in fold_reg_weights],
        "fold_clf_weights": [[round(float(x), 4) for x in w] for w in fold_clf_weights],
        "nested_reg_clean_cv": {
            "R2_mean": r2_m, "R2_std": r2_s,
            "RMSE_mean": rmse_m, "RMSE_std": rmse_s,
            "MAE_mean": mae_m, "MAE_std": mae_s,
            "MAPE_mean": mape_m, "MAPE_std": mape_s,
            "OOF_R2": nested_reg_clean_oof["R2"],
            "OOF_RMSE": nested_reg_clean_oof["RMSE"],
            "OOF_MAE": nested_reg_clean_oof["MAE"],
        },
        "nested_clf_cv": {
            "Accuracy_mean": acc_m, "Accuracy_std": acc_s,
            "Precision_mean": prec_m, "Precision_std": prec_s,
            "Recall_mean": rec_m, "Recall_std": rec_s,
            "F1_mean": f1_m, "F1_std": f1_s,
            "ROC_AUC_mean": auc_m, "ROC_AUC_std": auc_s,
            "Gini_mean": gini_m, "Gini_std": gini_s,
            "OOF_ROC_AUC": nested_clf_oof["ROC_AUC"],
            "OOF_Gini": nested_clf_oof["Gini"],
        },
        "nested_oof_lb": float(nested_lb),
        "threshold_audit": {
            "target_precision": 0.72,
            "fold_thresholds": fold_thresholds,
            "mean_threshold": mean_th,
            "untouched_precision": round(op_prec, 4),
            "untouched_precision_ci95": [round(prec_ci[0], 4), round(prec_ci[1], 4)],
            "untouched_recall": round(op_rec, 4),
            "untouched_recall_ci95": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
            "untouched_f1": round(op_f1, 4),
            "untouched_accuracy": round(op_acc, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "interval_audit": {
            "nominal_coverage": 0.80,
            "fold_q80_rel": [round(float(x), 5) for x in fold_q80s],
            "mean_q80_rel": round(mean_q80, 5),
            "untouched_overall_coverage": round(overall_cov, 4),
            "untouched_overall_ci95": [round(overall_cov_ci[0], 4), round(overall_cov_ci[1], 4)],
            "by_locality": cov_by_loc,
        },
        "base_reg_clean_oof": {k: regression_metrics(y_reg[clean_mask], oof_reg[k][clean_mask]) for k in reg_names},
        "base_clf_oof": {k: classification_metrics(y_clf, oof_clf[k]) for k in clf_names},
    }

    audit_path = RESULTS_DIR / "v2_validation_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    np.savez_compressed(
        PREDS_DIR / "v2_ensemble_preds.npz",
        oof_reg=nested_oof_r,
        oof_clf=nested_oof_c,
        test_reg=nested_test_r,
        test_clf=nested_test_c,
    )

    sub = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_REG: np.clip(nested_test_r, 0, None),
        TARGET_CLF: np.clip(nested_test_c, 0, 1),
    })
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"\n[Saved] {audit_path}, {PREDS_DIR / 'v2_ensemble_preds.npz'}, and outputs/submission.csv ({sub.shape})")


if __name__ == "__main__":
    main()
