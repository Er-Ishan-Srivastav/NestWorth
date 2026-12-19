"""
Trains the winning 74.1 V2 Ensembles on full training data, calibrates the empirical
80% prediction band and >=72%-precision fast-sale threshold from 5-fold V2 OOF predictions,
pre-computes per-locality What-If sensitivities (+100 sq ft, +1 BHK, +1 km metro),
and saves a single production bundle for the Streamlit 'Smart Price' app.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, SplineTransformer
from xgboost import XGBRegressor, XGBClassifier

from src.config import MODEL_DIR, OUTPUT_DIR, SEED
from src.cv_utils import load_data, PREDS_DIR
from src.metrics import classification_metrics
from src.optimize_lb import EnhancedDomainEngineer, NUM_V2, POLY_CORE, POLY_REST, CAT_V2


def _build_poly_ct():
    return ColumnTransformer([
        ("poly", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("p", PolynomialFeatures(2, include_bias=False)),
        ]), POLY_CORE),
        ("rest", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), POLY_REST),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])


def _build_tree_ct(scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_V2),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_V2),
    ])


def _build_spline_ct():
    return ColumnTransformer([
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


def _transform_poly_loc(df, ct_poly, loc_ohe):
    M = ct_poly.transform(df)
    L = loc_ohe.transform(df[["locality"]])
    a = df["area_clean"].values[:, None] / 1000.0
    m = df["metro_km"].values[:, None] / 5.0
    g = df["grade_ord"].values[:, None]
    return np.hstack([M, L * a, L * m, L * g])


def predict_reg_ensemble(bundle, df):
    eng_df = bundle["engineer"].transform(df)
    w = bundle["reg_weights"]
    p_pc = bundle["reg_poly_clean"].predict(_transform_poly_loc(eng_df, bundle["ct_poly_clean"], bundle["loc_ohe_clean"]))
    p_pf = bundle["reg_poly_full"].predict(_transform_poly_loc(eng_df, bundle["ct_poly_full"], bundle["loc_ohe_full"]))
    X_t = bundle["ct_tree_clean"].transform(eng_df)
    p_xgb = bundle["reg_xgb"].predict(X_t)
    p_hgb = bundle["reg_hgb"].predict(X_t)
    p_mlp = bundle["reg_mlp"].predict(bundle["ct_scale_clean"].transform(eng_df))
    pred = (
        w["poly_clean"] * p_pc
        + w["poly_full"] * p_pf
        + w["xgb"] * p_xgb
        + w["hgb"] * p_hgb
        + w["mlp"] * p_mlp
    )
    return np.clip(pred, 5.0, None)


def predict_clf_ensemble(bundle, df):
    eng_df = bundle["engineer"].transform(df)
    w = bundle["clf_weights"]
    X_s = bundle["ct_clf_scale"].transform(eng_df)
    X_sp = bundle["ct_clf_spline"].transform(eng_df)
    X_t = bundle["ct_clf_tree"].transform(eng_df)
    p_lr = bundle["clf_lr"].predict_proba(X_s)[:, 1]
    p_sp = bundle["clf_spline"].predict_proba(X_sp)[:, 1]
    p_xgb = bundle["clf_xgb"].predict_proba(X_t)[:, 1]
    p_hgb = bundle["clf_hgb"].predict_proba(X_t)[:, 1]
    prob = w["lr"] * p_lr + w["spline"] * p_sp + w["xgb"] * p_xgb + w["hgb"] * p_hgb
    return np.clip(prob, 0.0, 1.0)


def compute_locality_what_if(bundle, X_clean):
    rows = []
    for loc, grp in X_clean.groupby("locality"):
        base_row = pd.DataFrame([{
            "locality": loc,
            "area_sqft": float(grp["area_sqft"].median()),
            "bhk": int(round(grp["bhk"].median())),
            "bathrooms": int(round(grp["bathrooms"].median())),
            "floor": int(round(grp["floor"].median())),
            "total_floors": int(round(grp["total_floors"].median())),
            "age_years": int(round(grp["age_years"].median())),
            "furnishing": str(grp["furnishing"].mode().iloc[0]),
            "parking_slots": int(round(grp["parking_slots"].median())),
            "metro_km": float(round(grp["metro_km"].median(), 1)),
            "school_rating": float(round(grp["school_rating"].median(), 1)),
            "amenities_score": int(round(grp["amenities_score"].median())),
            "facing": str(grp["facing"].mode().iloc[0]),
            "builder_grade": str(grp["builder_grade"].mode().iloc[0]),
            "listing_month": 6,
        }])
        base_price = float(predict_reg_ensemble(bundle, base_row)[0])
        df_area = base_row.copy(); df_area["area_sqft"] += 100.0
        df_bhk = base_row.copy(); df_bhk["bhk"] = min(4, int(df_bhk["bhk"].iloc[0]) + 1)
        df_metro = base_row.copy(); df_metro["metro_km"] += 1.0

        rows.append({
            "locality": loc,
            "typical_price_lakh": round(base_price, 2),
            "delta_per_100_sqft": round(float(predict_reg_ensemble(bundle, df_area)[0]) - base_price, 2),
            "delta_per_1_bhk": round(float(predict_reg_ensemble(bundle, df_bhk)[0]) - base_price, 2),
            "delta_per_1_km_metro": round(float(predict_reg_ensemble(bundle, df_metro)[0]) - base_price, 2),
        })
    return pd.DataFrame(rows).sort_values("typical_price_lakh", ascending=False).reset_index(drop=True)


def train_and_save_production():
    train, _, X, y_reg, y_clf, _ = load_data()

    bhk_med = X.groupby("bhk")["area_sqft"].median()
    clean_mask = (X["area_sqft"] <= 3.5 * X["bhk"].map(bhk_med)).values
    X_clean, y_reg_clean = X.iloc[clean_mask].copy(), y_reg[clean_mask]

    eng = EnhancedDomainEngineer(smoothing=5.0).fit(X, price_lakh=y_reg)
    df_clean = eng.transform(X_clean)
    df_full = eng.transform(X)

    # 1. Regression V2 Ensemble (exact CV-learned weights)
    reg_weights = {"poly_clean": 0.462, "poly_full": 0.175, "xgb": 0.192, "hgb": 0.063, "mlp": 0.107}

    ct_poly_clean = _build_poly_ct().fit(df_clean)
    loc_ohe_clean = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df_clean[["locality"]])
    reg_poly_clean = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(
        _transform_poly_loc(df_clean, ct_poly_clean, loc_ohe_clean), y_reg_clean
    )

    ct_poly_full = _build_poly_ct().fit(df_full)
    loc_ohe_full = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df_full[["locality"]])
    reg_poly_full = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(
        _transform_poly_loc(df_full, ct_poly_full, loc_ohe_full), y_reg
    )

    ct_tree_clean = _build_tree_ct(scale=False).fit(df_clean)
    X_tc = ct_tree_clean.transform(df_clean)
    reg_xgb = XGBRegressor(
        n_estimators=550, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.75, min_child_weight=4, reg_lambda=4.0, reg_alpha=0.5,
        random_state=SEED, n_jobs=-1
    ).fit(X_tc, y_reg_clean)
    reg_hgb = HistGradientBoostingRegressor(
        max_iter=350, max_depth=4, learning_rate=0.035, min_samples_leaf=15,
        l2_regularization=3.0, random_state=SEED
    ).fit(X_tc, y_reg_clean)

    ct_scale_clean = _build_tree_ct(scale=True).fit(df_clean)
    reg_mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64), alpha=1.0, learning_rate_init=0.005,
        early_stopping=True, max_iter=300, random_state=SEED
    ).fit(ct_scale_clean.transform(df_clean), y_reg_clean)

    # 2. Classification V2 Ensemble (exact CV-learned weights)
    clf_weights = {"lr": 0.263, "spline": 0.223, "xgb": 0.227, "hgb": 0.288}

    ct_clf_scale = _build_tree_ct(scale=True).fit(df_full)
    clf_lr = LogisticRegression(max_iter=2000).fit(ct_clf_scale.transform(df_full), y_clf)

    ct_clf_spline = _build_spline_ct().fit(df_full)
    clf_spline = LogisticRegression(max_iter=2000).fit(ct_clf_spline.transform(df_full), y_clf)

    ct_clf_tree = _build_tree_ct(scale=False).fit(df_full)
    X_cf = ct_clf_tree.transform(df_full)
    clf_xgb = XGBClassifier(
        n_estimators=320, max_depth=2, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=5, reg_lambda=4.0, reg_alpha=0.5,
        random_state=SEED, n_jobs=-1
    ).fit(X_cf, y_clf)
    clf_hgb = HistGradientBoostingClassifier(
        max_iter=220, max_depth=3, learning_rate=0.035, min_samples_leaf=25,
        l2_regularization=4.0, random_state=SEED
    ).fit(X_cf, y_clf)

    # 3. Calibrate 80% price band & >=72%-precision badge threshold from V2 OOF predictions
    rel_band_pct = 0.145
    fast_th = 0.55
    v2_npz = PREDS_DIR / "v2_ensemble_preds.npz"
    if v2_npz.exists():
        d = np.load(v2_npz)
        oof_r, oof_c = d["oof_reg"], d["oof_clf"]
        rel_err = np.abs(y_reg[clean_mask] - oof_r[clean_mask]) / np.clip(oof_r[clean_mask], 1.0, None)
        rel_band_pct = float(np.percentile(rel_err, 80))
        for t in np.linspace(0.45, 0.70, 51):
            if classification_metrics(y_clf, oof_c, threshold=float(t))["Precision"] >= 0.72:
                fast_th = round(float(t), 2)
                break

    bg_sample = X_clean.sample(n=40, random_state=SEED).reset_index(drop=True)

    bundle = {
        "engineer": eng,
        "reg_weights": reg_weights,
        "ct_poly_clean": ct_poly_clean, "loc_ohe_clean": loc_ohe_clean, "reg_poly_clean": reg_poly_clean,
        "ct_poly_full": ct_poly_full, "loc_ohe_full": loc_ohe_full, "reg_poly_full": reg_poly_full,
        "ct_tree_clean": ct_tree_clean, "reg_xgb": reg_xgb, "reg_hgb": reg_hgb,
        "ct_scale_clean": ct_scale_clean, "reg_mlp": reg_mlp,
        "clf_weights": clf_weights,
        "ct_clf_scale": ct_clf_scale, "clf_lr": clf_lr,
        "ct_clf_spline": ct_clf_spline, "clf_spline": clf_spline,
        "ct_clf_tree": ct_clf_tree, "clf_xgb": clf_xgb, "clf_hgb": clf_hgb,
        "fast_sale_threshold": fast_th,
        "interval_80_rel_pct": rel_band_pct,
        "background_sample": bg_sample,
        "localities": sorted(X["locality"].unique().tolist()),
        "furnishings": ["Unfurnished", "Semi-furnished", "Furnished"],
        "facings": sorted(X["facing"].unique().tolist()),
        "builder_grades": ["A", "B", "C"],
    }

    what_if_df = compute_locality_what_if(bundle, X_clean)
    bundle["locality_what_if"] = what_if_df
    what_if_df.to_csv(OUTPUT_DIR / "locality_what_if_sensitivity.csv", index=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_file = MODEL_DIR / "nestworth_production.joblib"
    joblib.dump(bundle, out_file, compress=3)

    # Smoke test on exact hackathon Demo Story: Baner, 2 BHK, 950 sq ft, 8 yrs old, Semi-furnished
    demo_row = pd.DataFrame([{
        "locality": "Baner", "area_sqft": 950, "bhk": 2, "bathrooms": 2,
        "floor": 6, "total_floors": 14, "age_years": 8, "furnishing": "Semi-furnished",
        "parking_slots": 1, "metro_km": 2.5, "school_rating": 3.8, "amenities_score": 6,
        "facing": "East", "builder_grade": "B", "listing_month": 6,
    }])
    demo_price = float(predict_reg_ensemble(bundle, demo_row)[0])
    demo_prob = float(predict_clf_ensemble(bundle, demo_row)[0])
    demo_band = demo_price * rel_band_pct

    print("=== PRODUCTION V2 ARTIFACT SAVED (74.1 MODEL) ===")
    print(f"File           : {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
    print(f"80% Band (±%)  : ±{rel_band_pct * 100:.1f}% | Fast-Sale Threshold (>=72% Prec): {fast_th:.2f}")
    print(f"Demo Story     : Baner | 2 BHK | 950 sq ft | 8 yrs | Semi-furnished")
    print(f"  -> Fair Price    : ₹{demo_price:.1f} Lakh (±₹{demo_band:.1f}L)")
    print(f"  -> 30d Sell Prob : {demo_prob * 100:.1f}% (Fast-Sale Badge >= {fast_th * 100:.0f}%)")
    print("\n--- Per-Locality What-If Price Sensitivity (Lakh INR) ---")
    print(what_if_df.to_string(index=False))


if __name__ == "__main__":
    train_and_save_production()
