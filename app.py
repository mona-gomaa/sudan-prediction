import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ====================== Page Config ======================
st.set_page_config(page_title="Sudan Predictor", page_icon="🇸🇩", layout="centered")

st.title("🇸🇩 Sudan Disaster & Health Predictor")
st.markdown("### أدخلي السنة والقيم المطلوبة للتنبؤ")

st.divider()

# ====================== Load Models ======================
@st.cache_resource
def load_models():
    models = {}
    try:
        models["UHC"] = joblib.load("model_UHC.pkl")
        models["Events"] = joblib.load("model_events.pkl")
        models["Fatalities"] = joblib.load("model_3.pkl")
        return models
    except Exception as e:
        st.error(f"خطأ في تحميل الموديل: {e}")
        st.stop()

models = load_models()

# ====================== Inputs ======================
year = st.number_input("السنة", min_value=2000, max_value=2035, value=2025, step=1)

uhc_manual = st.number_input(
    "مؤشر التغطية الصحية UHC (اختياري)", 
    min_value=0.0, max_value=100.0, 
    value=50.0, step=0.1
)

events_manual = st.number_input(
    "عدد الأحداث السنوية (اختياري)", 
    min_value=0, max_value=5000, 
    value=0, step=1
)

st.divider()

# ====================== Prediction ======================
if st.button("🔮 ابدأ التنبؤ", type="primary", use_container_width=True):

    with st.spinner("جاري التنبؤ..."):
        
        # --- Predict Events ---
        # نفترض إن model_events مدرب على Year + UHC (أو نستخدم قيم افتراضية)
        # لتجنب الخطأ، هنستخدم Year + متوسط UHC
        X_events = np.array([[year, 50.0]])   # Year + dummy UHC (عدليه لو عارفة الـ features بالظبط)
        
        try:
            events_log = models["Events"].predict(X_events)[0]
            events_pred = np.expm1(events_log)
        except:
            # لو لسه فيه خطأ، نجرب Year فقط (لو الموديل مدرب على feature واحد)
            X_events = np.array([[year]])
            events_log = models["Events"].predict(X_events)[0]
            events_pred = np.expm1(events_log)

        # استخدام القيمة اليدوية لو موجودة
        if events_manual > 0:
            events_pred = float(events_manual)

        # --- Predict Fatalities ---
        X_fat = np.array([[events_log]])          # model_3 يتوقع log(events)
        fat_log = models["Fatalities"].predict(X_fat)[0]
        fat_pred = np.expm1(fat_log)

        # --- Predict UHC ---
        X_uhc = np.array([[year]])
        uhc_log = models["UHC"].predict(X_uhc)[0]
        uhc_pred = np.expm1(uhc_log)

        if uhc_manual > 0:
            uhc_pred = uhc_manual

    # ====================== Results ======================
    st.success("### النتائج المتوقعة")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🏥 UHC Service Coverage", f"{uhc_pred:.2f}")
    with col2:
        st.metric("⚠️ Yearly Events", f"{int(round(events_pred)):,}")
    with col3:
        st.metric("💀 Yearly Fatalities", f"{int(round(fat_pred)):,}")

else:
    st.info("اضغطي على زر 'ابدأ التنبؤ' بعد إدخال البيانات")

st.caption("Random Forest Models • Streamlit")
