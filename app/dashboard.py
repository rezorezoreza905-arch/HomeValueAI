import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import METRICS_PATH, IMPORTANCE_PATH
from src.predict import load_model, predict_price

st.set_page_config(
    page_title="HomeValue AI",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main {background: #f7f9fc;}
    .block-container {padding-top: 2rem; max-width: 1200px;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e8edf5;
        padding: 18px; border-radius: 14px;
    }
    .hero {
        padding: 26px; border-radius: 18px; color: white;
        background: linear-gradient(115deg, #10243e, #245b86);
        margin-bottom: 20px;
    }
    .muted {color: #63748b;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>🏡 HomeValue AI</h1>'
    '<p>Machine-learning powered California housing value estimator</p></div>',
    unsafe_allow_html=True,
)

@st.cache_resource
def get_model():
    return load_model()

if not METRICS_PATH.exists():
    st.warning("مدل هنوز آموزش داده نشده است. ابتدا در ترمینال دستور زیر را اجرا کن:")
    st.code("python -m src.train")
    st.stop()

report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
metrics = report["metrics"][report["selected_model"]]

with st.sidebar:
    st.header("مشخصات پروژه")
    st.caption("HomeValue AI · ML Demo")
    st.info("این نسخه با داده‌های تاریخی مناطق کالیفرنیا آموزش دیده است.")
    st.markdown("**مدل انتخاب‌شده**")
    st.write(report["selected_model"].replace("_", " ").title())
    st.divider()
    st.caption("نسخه نمایشی آموزشی؛ نه ارزیابی رسمی ملک.")

tab_predict, tab_insights, tab_about = st.tabs(
    ["🔎 تخمین قیمت", "📊 عملکرد مدل", "ℹ️ درباره پروژه"]
)

with tab_predict:
    st.subheader("مشخصات منطقه را وارد کن")
    st.caption("ویژگی‌ها مربوط به میانگین یک منطقه آماری هستند، نه یک واحد مسکونی منفرد.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            med_inc = st.number_input("Median income (ده‌هزار دلار)", min_value=0.1, max_value=20.0, value=5.0, step=0.1)
            house_age = st.number_input("میانگین سن خانه‌ها (سال)", min_value=0.0, max_value=60.0, value=25.0)
            ave_rooms = st.number_input("میانگین تعداد اتاق", min_value=1.0, max_value=20.0, value=5.0, step=0.1)
        with c2:
            ave_bedrms = st.number_input("میانگین تعداد اتاق‌خواب", min_value=0.5, max_value=10.0, value=1.0, step=0.1)
            population = st.number_input("جمعیت منطقه", min_value=1.0, max_value=50000.0, value=1000.0, step=50.0)
            ave_occup = st.number_input("میانگین افراد هر خانوار", min_value=0.5, max_value=20.0, value=3.0, step=0.1)
        with c3:
            latitude = st.number_input("عرض جغرافیایی", min_value=32.0, max_value=42.5, value=37.5, step=0.1)
            longitude = st.number_input("طول جغرافیایی", min_value=-125.0, max_value=-114.0, value=-119.5, step=0.1)
            st.caption("محدوده جغرافیایی کالیفرنیا")

        submitted = st.form_submit_button("محاسبه قیمت تخمینی", type="primary", use_container_width=True)

    if submitted:
        values = {
            "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms, "Population": population,
            "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude,
        }
        try:
            estimate = predict_price(values, model=get_model())
            st.success("پیش‌بینی با موفقیت انجام شد.")
            st.markdown(f"<h2 style='color:#2563eb; background-color:#f0f4f8; padding:15px; border-radius:10px;'>${estimate:,.0f}</h2>",unsafe_allow_html=True)
            st.caption("خروجی مدل به دلار آمریکا تبدیل شده است. این مقدار عدم‌قطعیت دارد و قیمت قطعی یک خانه نیست.")
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))

with tab_insights:
    st.subheader("ارزیابی مدل روی داده‌های آزمون")
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{metrics['r2']:.3f}")
    m2.metric("MAE", f"${metrics['mae_usd']:,.0f}")
    m3.metric("RMSE", f"${metrics['rmse_usd']:,.0f}")
    st.caption("این معیارها روی بخش آزمون نگه‌داشته‌شده محاسبه شده‌اند؛ عملکرد آینده تضمین‌شده نیست.")

    comparison = pd.DataFrame([
        {"مدل": name.replace("_", " ").title(), "R²": values["r2"],
         "MAE (USD)": values["mae_usd"], "RMSE (USD)": values["rmse_usd"]}
        for name, values in report["metrics"].items()
    ])
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    if IMPORTANCE_PATH.exists():
        importance = pd.read_csv(IMPORTANCE_PATH)
        fig = px.bar(
            importance.sort_values("importance"),
            x="importance", y="feature", orientation="h",
            title="اهمیت ویژگی‌ها در مدل",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("مدل انتخاب‌شده اهمیت ویژگی داخلی ارائه نمی‌کند؛ نمودار در این نسخه نمایش داده نمی‌شود.")

with tab_about:
    st.subheader("درباره HomeValue AI")
    st.write(
        "این پروژه یک نمونه end-to-end برای یادگیری چرخه ساخت محصول ML است: "
        "دریافت داده، آموزش، ارزیابی، ذخیره pipeline و ارائه پیش‌بینی از طریق رابط وب."
    )
    st.warning(
        "محدودیت مهم: داده‌ها مربوط به کالیفرنیا و سرشماری‌های تاریخی هستند. "
        "برای استفاده واقعی در بازار مسکن کشور دیگر باید دیتاست معتبر همان بازار تهیه و مدل دوباره آموزش داده شود."
    )
    st.markdown("**ویژگی‌های مدل:**")
    st.write(", ".join(report["features"]))
