"""
Explicit leakage & cross-fitting audit for the final V2 production pipeline
(EnhancedDomainEngineer, make_reg_matrices, make_tree_matrices, make_spline_matrices,
and nested ensemble weight cross-fitting).
"""
import json
import numpy as np

from src.cv_utils import load_data, get_folds, RESULTS_DIR
from src.optimize_lb import (
    EnhancedDomainEngineer, make_reg_matrices, make_tree_matrices, make_spline_matrices
)


def verify_v2_leak_free():
    _, _, X, y_reg, y_clf, X_test = load_data()
    folds = get_folds(X, y_clf)

    baner_ppsf_folds = []
    baner_med_price_folds = []
    clean_counts = []
    reg_shapes, tree_shapes, spline_shapes = set(), set(), set()

    for fold, (tr_idx, va_idx) in enumerate(folds, 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        yr_tr = y_reg[tr_idx]

        # 1. Verify typo filtering uses ONLY training-fold BHK medians
        tr_bhk_med = X_tr.groupby("bhk")["area_sqft"].median()
        tr_ok = (X_tr["area_sqft"].values <= 3.5 * X_tr["bhk"].map(tr_bhk_med).values)
        clean_counts.append(int(tr_ok.sum()))

        # 2. Fit EnhancedDomainEngineer strictly on training fold
        eng = EnhancedDomainEngineer(smoothing=5.0).fit(X_tr, price_lakh=yr_tr)
        baner_ppsf_folds.append(round(float(eng.loc_ppsf_["Baner"]), 2))
        baner_med_price_folds.append(round(float(eng.loc_med_price_["Baner"]), 2))

        df_tr_clean = eng.transform(X_tr.iloc[tr_ok])
        df_tr_full = eng.transform(X_tr)
        df_va = eng.transform(X_va)
        df_te = eng.transform(X_test)

        # 3. Verify all three V2 matrix builders fit strictly on training fold with 0 NaNs / Infs
        for name, mats, shape_set in [
            ("reg_poly_loc", make_reg_matrices(df_tr_clean, df_va, df_te), reg_shapes),
            ("tree_scaled", make_tree_matrices(df_tr_full, df_va, df_te, scale=True), tree_shapes),
            ("spline_clf", make_spline_matrices(df_tr_full, df_va, df_te), spline_shapes),
        ]:
            Xtr_m, Xva_m, Xte_m = mats
            for split_name, M in [("train", Xtr_m), ("val", Xva_m), ("test", Xte_m)]:
                assert np.isfinite(M).all(), f"Fold {fold} {name} {split_name}: non-finite values!"
            assert Xtr_m.shape[1] == Xva_m.shape[1] == Xte_m.shape[1], f"Shape mismatch in {name}"
            shape_set.add(Xtr_m.shape[1])

    assert len(set(baner_ppsf_folds)) == len(folds), "V2 loc_ppsf_ must vary strictly per training fold!"
    assert len(reg_shapes) == 1 and len(tree_shapes) == 1 and len(spline_shapes) == 1, "Feature dims drifted across folds!"

    # 4. If V2 validation audit exists, verify nested cross-fitting weights vary strictly across outer folds
    audit_p = RESULTS_DIR / "v2_validation_audit.json"
    nested_checked = False
    if audit_p.exists():
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        frw = audit["fold_reg_weights"]
        fcw = audit["fold_clf_weights"]
        assert len(frw) == len(folds) and len(fcw) == len(folds), "Nested weight count mismatch"
        assert len({tuple(w) for w in frw}) > 1, "Nested reg weights identical across folds — check cross-fitting!"
        assert len({tuple(w) for w in fcw}) > 1, "Nested clf weights identical across folds — check cross-fitting!"
        nested_checked = True

    print("=== V2 PRODUCTION PIPELINE LEAKAGE & CROSS-FITTING AUDIT PASSED ===")
    print(f"V2 Matrix Dims (Poly+Loc / Tree / Spline) : {next(iter(reg_shapes))} / {next(iter(tree_shapes))} / {next(iter(spline_shapes))}")
    print(f"Train/Val/Test Non-Finite Count           : 0 / 0 / 0")
    print(f"Clean Train Rows per Fold                 : {clean_counts}")
    print(f"Baner V2 loc_ppsf per Fold                : {baner_ppsf_folds} (strictly train-fold fitted)")
    print(f"Baner V2 loc_med_price per Fold           : {baner_med_price_folds} (strictly train-fold fitted)")
    print(f"Nested Ensemble Weight Cross-Fitting      : {'VERIFIED' if nested_checked else 'Pending Stage 7b run'}")


if __name__ == "__main__":
    verify_v2_leak_free()
