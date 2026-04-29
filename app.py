import streamlit as st
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

# ====================== Page Configuration ======================
st.set_page_config(
    page_title="Sudan Disaster Predictor",
    page_icon="🇸🇩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================== Custom CSS for better look ======================
st.markdown("""
    <style>
        .main-header {
            font-size: 42px;
            font-weight: bold;
            color: #1E3A8A;
            text-align: center;
        }
        .subheader {
            font-size: 24px;
            color: #334155;
        }
        .stMetric {
            background-color: #f8fafc;
            border-radius: 10px;
            padding: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# ====================== Title ======================
st.markdown('<p class="main-header">🇸🇩 Sudan Refugee & Disaster Predictor</p>', unsafe_allow_html=True)
st.markdown("### نموذج التنبؤ بمؤشرات الكوارث والصحة في السودان")

st.markdown("---")

# ====================== Load Models ======================
@st.cache_resource
def load_models():
    try:
        models = {
            "UHC": joblib.load("model_UHC.pkl"),
            "Events": joblib.load("model_events.pkl"),
            "Fatalities": joblib.load("model_3.pkl")
        }
        return models
    except Exception as e:
        st.error(f"❌ خطأ في تحميل الموديلات: {e}")
        st.stop()

models = load_models()

# ====================== Sidebar ======================
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/0/01/Flag_of_Sudan.svg", width=120)
    st.header("🔧 المدخلات")
    
    year = st.slider("اختر السنة", min_value=2000, max_value=2035, value=2025, step=1)
    
    st.markdown("---")
    
    uhc_manual = st.number_input(
        "مؤشر التغطية الصحية (UHC) - اختياري",
        min_value=0.0,
        max_value=100.0,
        value=45.0,
        step=0.1,
        help="أدخلي قيمة معروفة إذا أردتِ تجاوز التنبؤ التلقائي"
    )
    
    events_manual = st.number_input(
        "عدد الأحداث السنوية - اختياري",
        min_value=0,
        max_value=10000,
        value=0,
        step=1,
        help="أدخلي رقم الأحداث إذا أردتِ استخدام قيمة يدوية"
    )

    st.markdown("---")
    st.caption(f"التاريخ الحالي: {datetime.now().strftime('%Y-%m-%d')}")

# ====================== Main Content ======================
col_title1, col_title2 = st.columns([3,1])
with col_title1:
    st.subheader(f"📊 التنبؤ لعام **{year}**")

# ====================== Prediction ======================
if st.button("🚀 ابدأ التنبؤ", type="primary", use_container_width=True):
    
    with st.spinner("جاري حساب التنبؤات..."):
        
        # Predict Events
        X_year = np.array([[year]])
        events_pred = np.expm1(models["Events"].predict(X_year)[0])
        
        # Use manual events if provided
        if events_manual > 0:
            events_pred = events_manual
        
        # Predict Fatalities
        X_fat = np.array([[np.log1p(events_pred)]])
        fat_pred = np.expm1(models["Fatalities"].predict(X_fat)[0])
        
        # Predict UHC
        uhc_pred = np.expm1(models["UHC"].predict(X_year)[0])
        if uhc_manual > 0:
            uhc_pred = uhc_manual

    # ====================== Results ======================
    st.success("### ✅ تم التنبؤ بنجاح")
    
    c1, c2, c3 = st.columns(3, gap="large")
    
    with c1:
        st.metric(
            label="🏥 مؤشر التغطية الصحية (UHC)",
            value=f"{uhc_pred:.2f}",
            delta="من 100"
        )
    
    with c2:
        st.metric(
            label="⚠️ عدد الأحداث السنوية",
            value=f"{int(round(events_pred)):,}"
        )
    
    with c3:
        st.metric(
            label="💀 عدد الوفيات المتوقع",
            value=f"{int(round(fat_pred)):,}"
        )

    st.markdown("---")

    # ====================== Interpretation ======================
    st.subheader("📌 تفسير النتائج")
    st.info(f"""
    - **UHC**: كلما زادت القيمة كلما كانت الخدمات الصحية أفضل.  
    - **عدد الأحداث**: التنبؤ بعدد الكوارث أو الأحداث السنوية.  
    - **عدد الوفيات**: يعتمد بشكل أساسي على عدد الأحداث.
    """)

else:
    st.info("👈 اضغطي على زر **ابدأ التنبؤ** بعد اختيار السنة والقيم المطلوبة")

# ====================== Footer ======================
st.markdown("---")
st.caption(
    "تم التطوير باستخدام Random Forest Regressor | "
    "البيانات من 2000 إلى 2022 | "
    "Built with Streamlit 🎈"
)
