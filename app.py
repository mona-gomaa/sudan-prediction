import streamlit as st
import numpy as np
import joblib

# ====================== Page Config ======================
st.set_page_config(
    page_title="Sudan Disaster Predictor",
    page_icon="🇸🇩",
    layout="centered"
)

st.title("🇸🇩 Sudan Disaster & Health Predictor")
st.markdown("### أدخلي السنة والقيم المطلوبة للتنبؤ")

st.divider()

# ====================== Load Models ======================
@st.cache_resource
def load_models():
    try:
        return {
            "UHC": joblib.load("model_UHC.pkl"),
            "Events": joblib.load("model_events.pkl"),
            "Fatalities": joblib.load("model_3.pkl")
        }
    except Exception as e:
        st.error(f"❌ خطأ في تحميل الموديلات: {e}")
        st.stop()

models = load_models()

# ====================== User Inputs ======================
year = st.number_input("السنة", min_value=2000, max_value=2035, value=2025, step=1)

uhc_input = st.number_input(
    "مؤشر التغطية الصحية UHC (اختياري)", 
    min_value=0.0, 
    max_value=100.0, 
    value=48.0, 
    step=0.1
)

events_input = st.number_input(
    "عدد الأحداث السنوية (اختياري)", 
    min_value=0, 
    max_value=10000, 
    value=0, 
    step=1
)

st.divider()

# ====================== Prediction ======================
if st.button("🔮 ابدأ التنبؤ", type="primary", use_container_width=True):

    with st.spinner("جاري حساب التنبؤات..."):

        # 1. Predict UHC (if not manually entered)
        if uhc_input <= 0:
            X_uhc = np.array([[year]])
            uhc_pred = np.expm1(models["UHC"].predict(X_uhc)[0])
        else:
            uhc_pred = uhc_input

        # 2. Predict Events (if not manually entered)
        if events_input <= 0:
            # Use Year + UHC as features (most likely what the model expects)
            X_events = np.array([[year, uhc_pred]])
            events_log = models["Events"].predict(X_events)[0]
            events_pred = np.expm1(events_log)
        else:
            events_pred = float(events_input)
            events_log = np.log1p(events_pred)

        # 3. Predict Fatalities
        # Assuming model_3 expects [Year, UHC, Events_log]
        X_fatal = np.array([[year, uhc_pred, events_log]])
        fat_log = models["Fatalities"].predict(X_fatal)[0]
        fat_pred = np.expm1(fat_log)

    # ====================== Display Results ======================
    st.success("### ✅ النتائج المتوقعة لعام " + str(year))

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.metric("🏥 UHC Service Coverage Index", f"{uhc_pred:.2f}")
    
    with col2:
        st.metric("⚠️ Yearly Disaster Events", f"{int(round(events_pred)):,}")
    
    with col3:
        st.metric("💀 Yearly Fatalities", f"{int(round(fat_pred)):,}")

    st.divider()
    st.info("""
    **ملاحظة:**  
    - إذا أدخلتِ قيم UHC أو عدد الأحداث يدويًا، سيتم استخدامها.  
    - نموذج الوفيات يعتمد على السنة + UHC + عدد الأحداث.
    """)

else:
    st.info("👆 اضغطي على زر **ابدأ التنبؤ** بعد إدخال البيانات")

st.caption("Built with Random Forest • Streamlit")
