import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sudan Refugee & Disaster Predictor",
    page_icon="🇸🇩",
    layout="centered",
)

# ── Title ──────────────────────────────────────────────────────────────────────
st.title("🇸🇩 Sudan Refugee & Disaster Prediction Dashboard")
st.markdown(
    "This app uses **Random Forest** models trained on Sudan data (2000–2022) "
    "to predict three key indicators based on the selected year."
)
st.divider()

# ── Load models (with helpful error if .pkl files are missing) ─────────────────
MODEL_FILES = {
    "UHC Service Coverage Index": "model_UHC.pkl",
    "Yearly Events Total":        "model_events.pkl",
    "Yearly Fatalities Total":    "model_3.pkl",
}

models = {}
missing = []

BASE_DIR = os.path.dirname(__file__)

for label, fname in MODEL_FILES.items():
    path = os.path.join(BASE_DIR, fname)

    if os.path.exists(path):
        models[label] = joblib.load(path)
    else:
        missing.append(fname)

if missing:
    st.error(
        f"❌ The following model files were not found in the current directory:\n\n"
        + "\n".join(f"  • `{f}`" for f in missing)
        + "\n\nPlease make sure the `.pkl` files are uploaded with your app."
    )
    st.stop()
    
# ── Sidebar – inputs ───────────────────────────────────────────────────────────
st.sidebar.header("🔧 Prediction Inputs")

year = st.sidebar.slider(
    "Select Year",
    min_value=2000,
    max_value=2030,
    value=2024,
    step=1,
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Models trained on:** 2000 – 2022\n\n"
    "Years beyond 2022 are **extrapolations** – interpret with caution."
)

# ── Predict ────────────────────────────────────────────────────────────────────
X_input = np.array([[year]])

# Model 1 – UHC (log-transformed during training, need exp-1 to invert)
pred_UHC_log    = models["UHC Service Coverage Index"].predict(X_input)[0]
pred_UHC        = np.expm1(pred_UHC_log)          # invert log1p

# Model 2 – Events (log-transformed)
pred_events_log = models["Yearly Events Total"].predict(X_input)[0]
pred_events     = np.expm1(pred_events_log)

# Model 3 – Fatalities (uses Events as feature, so feed log-transformed events)
X_fatalities    = np.array([[pred_events_log]])
pred_fat_log    = models["Yearly Fatalities Total"].predict(X_fatalities)[0]
pred_fatalities = np.expm1(pred_fat_log)

# ── Results ────────────────────────────────────────────────────────────────────
st.subheader(f"📊 Predictions for Year **{year}**")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="🏥 UHC Service Coverage Index",
        value=f"{pred_UHC:.2f}",
        help="Universal Health Coverage index (0–100 scale)",
    )

with col2:
    st.metric(
        label="⚠️ Yearly Disaster Events",
        value=f"{int(round(pred_events))}",
        help="Predicted number of disaster events",
    )

with col3:
    st.metric(
        label="💀 Yearly Fatalities",
        value=f"{int(round(pred_fatalities))}",
        help="Predicted number of fatalities from disasters",
    )

st.divider()

# ── Trend chart over a range ───────────────────────────────────────────────────
st.subheader("📈 Trend Over Time (2000 – 2030)")

years_range = np.arange(2000, 2031).reshape(-1, 1)

uhc_vals  = np.expm1(models["UHC Service Coverage Index"].predict(years_range))
ev_logs   = models["Yearly Events Total"].predict(years_range)
ev_vals   = np.expm1(ev_logs)
fat_vals  = np.expm1(models["Yearly Fatalities Total"].predict(ev_logs.reshape(-1,1)))

chart_df = pd.DataFrame({
    "Year":                     years_range.flatten(),
    "UHC Index":                uhc_vals,
    "Disaster Events":          ev_vals,
    "Fatalities":               fat_vals,
}).set_index("Year")

tab1, tab2, tab3 = st.tabs(["🏥 UHC Index", "⚠️ Disaster Events", "💀 Fatalities"])

with tab1:
    st.line_chart(chart_df[["UHC Index"]])

with tab2:
    st.line_chart(chart_df[["Disaster Events"]])

with tab3:
    st.line_chart(chart_df[["Fatalities"]])

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Models: Random Forest Regressor (scikit-learn) | "
    "Features log-transformed with log1p during training. | "
    "Built with Streamlit 🎈"
)
