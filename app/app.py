import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.train_production import predict_reg_ensemble, predict_clf_ensemble

st.set_page_config(
    page_title="NestWorth Smart Price — Pune Housing AI",
    page_icon="🏠",
    layout="wide",
)

MODEL_PATH = ROOT / "outputs" / "models" / "nestworth_production.joblib"

FRIENDLY_LABELS = {
    "locality": "Locality",
    "area_sqft": "Floor Area (sq ft)",
    "bhk": "Configuration (BHK)",
    "bathrooms": "Bathrooms",
    "floor": "Floor Number",
    "total_floors": "Total Floors",
    "age_years": "Building Age (yrs)",
    "furnishing": "Furnishing Status",
    "parking_slots": "Parking Slots",
    "metro_km": "Distance to Metro (km)",
    "school_rating": "School Rating",
    "amenities_score": "Amenities Score",
    "facing": "Facing Direction",
    "builder_grade": "Builder Grade",
    "listing_month": "Listing Month",
}


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        st.error(f"Production model not found at `{MODEL_PATH}`. Run `python -m src.train_production` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def explain_single_listing(bundle, input_df):
    base_pred = float(predict_reg_ensemble(bundle, input_df)[0])
    bg = bundle["background_sample"]
    n_bg = len(bg)
    impacts = []

    for col in input_df.columns:
        perturbed = pd.concat([input_df] * n_bg, ignore_index=True)
        perturbed[col] = bg[col].values
        mean_without = float(predict_reg_ensemble(bundle, perturbed).mean())
        delta = base_pred - mean_without
        val = input_df[col].iloc[0]
        impacts.append({
            "feature_key": col,
            "feature": f"{FRIENDLY_LABELS.get(col, col)} = {val}",
            "impact_lakh": delta,
            "abs_impact": abs(delta),
        })

    return pd.DataFrame(impacts).sort_values("abs_impact", ascending=False).reset_index(drop=True)


bundle = load_bundle()

st.title("🏠 NestWorth — Smart Price & Quick-Sale Predictor")
st.caption("Pune Housing ML Case Study (Team 5 · C-DAC PGCP-BDA) | Public LB: 74.1 (R² = 0.918, ROC-AUC = 0.782)")

# Sidebar pre-loaded with exact Demo Story: Baner, 2 BHK, 950 sq ft, 8 yrs old, Semi-furnished
st.sidebar.header("📋 Enter Flat Details")
st.sidebar.caption("Pre-loaded with the Baner 2 BHK demo story — adjust any input live.")

localities = bundle["localities"]
locality = st.sidebar.selectbox("Locality", localities, index=localities.index("Baner"))
area_sqft = st.sidebar.slider("Floor Area (sq ft)", min_value=400, max_value=2500, value=950, step=25)
bhk = st.sidebar.select_slider("BHK", options=[1, 2, 3, 4], value=2)
bathrooms = st.sidebar.select_slider("Bathrooms", options=[1, 2, 3, 4, 5], value=2)
age_years = st.sidebar.slider("Property Age (years)", min_value=0, max_value=35, value=8, step=1)
furnishing = st.sidebar.selectbox("Furnishing", bundle["furnishings"], index=1)
builder_grade = st.sidebar.selectbox("Builder Grade", bundle["builder_grades"], index=1)

with st.sidebar.expander("More Property Details", expanded=True):
    total_floors = st.slider("Total Floors in Building", min_value=4, max_value=30, value=14)
    floor = st.slider("Flat Floor", min_value=0, max_value=total_floors, value=min(6, total_floors))
    metro_km = st.slider("Distance to Nearest Metro (km)", min_value=0.1, max_value=15.0, value=2.5, step=0.1)
    amenities_score = st.slider("Amenities Score (0–10)", min_value=0, max_value=10, value=6)
    school_rating = st.slider("Nearby School Rating (1.0–5.0)", min_value=1.0, max_value=5.0, value=3.8, step=0.1)
    parking_slots = st.select_slider("Parking Slots", options=[0, 1, 2], value=1)
    facing = st.selectbox("Facing", bundle["facings"], index=bundle["facings"].index("East"))
    listing_month = st.slider("Listing Month (1=Jan, 12=Dec)", min_value=1, max_value=12, value=6)

input_df = pd.DataFrame([{
    "locality": locality,
    "area_sqft": float(area_sqft),
    "bhk": int(bhk),
    "bathrooms": int(bathrooms),
    "floor": int(floor),
    "total_floors": int(total_floors),
    "age_years": int(age_years),
    "furnishing": furnishing,
    "parking_slots": int(parking_slots),
    "metro_km": float(metro_km),
    "school_rating": float(school_rating),
    "amenities_score": int(amenities_score),
    "facing": facing,
    "builder_grade": builder_grade,
    "listing_month": int(listing_month),
}])

pred_price = float(predict_reg_ensemble(bundle, input_df)[0])
band = pred_price * bundle["interval_80_rel_pct"]
low_p, high_p = max(10.0, pred_price - band), pred_price + band
sell_prob = float(predict_clf_ensemble(bundle, input_df)[0])
threshold = bundle["fast_sale_threshold"]
is_fast = sell_prob >= threshold

c1, c2, c3 = st.columns(3)
c1.metric(
    label="Estimated Fair Price",
    value=f"₹{pred_price:.1f} Lakh",
    delta=f"Range: ₹{low_p:.1f}L – ₹{high_p:.1f}L (±₹{band:.1f}L)",
    delta_color="off",
)
c2.metric(
    label="30-Day Quick-Sale Probability",
    value=f"{sell_prob * 100:.1f}%",
    delta=f"Likely to Sell Fast (≥{threshold * 100:.0f}%)" if is_fast else f"Standard Market Pace (<{threshold * 100:.0f}%)",
    delta_color="normal" if is_fast else "inverse",
)
c3.metric(
    label="Implied Rate per sq ft",
    value=f"₹{int((pred_price * 1e5) / area_sqft):,} / sq ft",
    delta=f"{locality} · {bhk} BHK · {furnishing}",
    delta_color="off",
)

if is_fast:
    st.success(f"**Fast-Sale Signal:** At {sell_prob * 100:.1f}% (above our {threshold * 100:.0f}% high-precision badge cutoff, ≥72% historical precision), this flat is strongly positioned to sell within 30 days.")
else:
    st.info(f"**Liquidity Advisory:** At {sell_prob * 100:.1f}% (below our {threshold * 100:.0f}% fast-sale badge cutoff), sellers in {locality} can accelerate closing by listing in festive months (Oct/Nov/Mar), upgrading furnishing, or pricing toward ₹{low_p:.1f}L–₹{pred_price:.1f}L.")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🔍 Top 3 Features Driving Price",
    "🎛️ What-If Price Simulator (+5 Bonus)",
    "🗺️ Locality Sensitivity Matrix (+100 sq ft / +1 BHK / +1 km Metro)",
])

with tab1:
    imp_df = explain_single_listing(bundle, input_df)
    top3 = imp_df.head(3)

    st.subheader("Top 3 Features That Moved This Flat's Price Most")
    st.caption("Exact marginal ₹ Lakh shift vs the Pune market reference distribution on the live 74.1 V2 Ensemble.")
    cols = st.columns(3)
    for col_ui, row in zip(cols, top3.itertuples()):
        sign = "+" if row.impact_lakh >= 0 else ""
        col_ui.metric(
            label=row.feature,
            value=f"{sign}₹{row.impact_lakh:.1f} Lakh",
            delta="Pushes price UP" if row.impact_lakh >= 0 else "Pulls price DOWN",
            delta_color="normal" if row.impact_lakh >= 0 else "inverse",
        )

    top8 = imp_df.head(8).sort_values("impact_lakh")
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in top8["impact_lakh"]]
    ax.barh(top8["feature"], top8["impact_lakh"], color=colors)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Price Contribution vs Pune Market Baseline (₹ Lakh)")
    ax.set_title(f"Feature Attribution Breakdown — {locality}, {bhk} BHK, {area_sqft} sq ft")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.subheader("Interactive What-If Sliders (Live Counterfactuals)")
    st.caption("Shift floor area, BHK count, or metro distance relative to your current flat to inspect live price and liquidity movement.")

    w1, w2, w3 = st.columns(3)
    delta_area = w1.slider("Add / Remove Area (sq ft)", min_value=-300, max_value=600, value=100, step=100)
    delta_bhk = w2.slider("Change BHK Count", min_value=-1, max_value=2, value=0, step=1)
    delta_metro = w3.slider("Change Metro Distance (km)", min_value=-2.0, max_value=5.0, value=0.0, step=0.5)

    sim_df = input_df.copy()
    sim_df["area_sqft"] = max(350.0, float(sim_df["area_sqft"].iloc[0] + delta_area))
    sim_df["bhk"] = int(np.clip(sim_df["bhk"].iloc[0] + delta_bhk, 1, 4))
    sim_df["metro_km"] = max(0.1, float(sim_df["metro_km"].iloc[0] + delta_metro))

    sim_price = float(predict_reg_ensemble(bundle, sim_df)[0])
    sim_prob = float(predict_clf_ensemble(bundle, sim_df)[0])

    s1, s2, s3 = st.columns(3)
    s1.metric("Current Fair Price", f"₹{pred_price:.1f} Lakh")
    s2.metric("What-If Fair Price", f"₹{sim_price:.1f} Lakh", delta=f"{sim_price - pred_price:+.2f} Lakh")
    s3.metric("What-If 30-Day Sale Prob", f"{sim_prob * 100:.1f}%", delta=f"{(sim_prob - sell_prob) * 100:+.1f} pp")

    d_100 = float(predict_reg_ensemble(bundle, input_df.assign(area_sqft=input_df["area_sqft"] + 100))[0]) - pred_price
    d_bhk = float(predict_reg_ensemble(bundle, input_df.assign(bhk=np.minimum(4, input_df["bhk"] + 1)))[0]) - pred_price
    d_met = float(predict_reg_ensemble(bundle, input_df.assign(metro_km=input_df["metro_km"] + 1.0))[0]) - pred_price

    st.markdown(
        f"**Instant Marginal Sensitivities for Your Flat in {locality}:** "
        f"`+100 sq ft` → **{d_100:+.2f}L** | "
        f"`+1 BHK` → **{d_bhk:+.2f}L** | "
        f"`+1 km farther from metro` → **{d_met:+.2f}L**"
    )

with tab3:
    st.subheader("Price Sensitivity Across All 12 Pune Localities")
    st.caption("Evaluated on each locality's typical listing using the live 74.1 V2 Ensemble under +100 sq ft, +1 BHK, and +1 km metro shifts.")

    wf_df = bundle["locality_what_if"].copy()
    display_wf = wf_df.rename(columns={
        "locality": "Locality",
        "typical_price_lakh": "Typical Price (₹L)",
        "delta_per_100_sqft": "Δ per +100 sq ft (₹L)",
        "delta_per_1_bhk": "Δ per +1 BHK (₹L)",
        "delta_per_1_km_metro": "Δ per +1 km Metro (₹L)",
    })
    st.dataframe(display_wf, hide_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    order = wf_df.sort_values("delta_per_100_sqft")
    axes[0].barh(order["locality"], order["delta_per_100_sqft"], color="#4f46e5")
    axes[0].set_title("Price Move per +100 sq ft (₹L)")

    order_b = wf_df.sort_values("delta_per_1_bhk")
    axes[1].barh(order_b["locality"], order_b["delta_per_1_bhk"], color="#10b981")
    axes[1].set_title("Price Move per +1 BHK (₹L)")

    order_m = wf_df.sort_values("delta_per_1_km_metro")
    axes[2].barh(order_m["locality"], order_m["delta_per_1_km_metro"], color="#f59e0b")
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_title("Price Move per +1 km from Metro (₹L)")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
