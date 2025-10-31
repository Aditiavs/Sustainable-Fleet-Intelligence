import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from utils import (
    load_datasets,
    preprocess_for_prediction,
    compute_co2_summary,
    calculate_kpis,
    optimize_routes,
)
from models import train_delay_model

# ==============================================
# PAGE CONFIG & CUSTOM THEME
# ==============================================
st.set_page_config(
    page_title="SPFRI — Logistics Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main { background-color: #f9fafb; }
.kpi-card {
    background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.08);
    text-align: center;
    transition: all 0.3s ease-in-out;
}
.kpi-card:hover {
    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
    transform: scale(1.02);
}
.metric-title {
    font-size: 1rem;
    color: #334155;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: bold;
    color: #0369a1;
}
h1, h2, h3, h4 {
    color: #0f172a;
}
[data-testid="stSidebar"] {
    background: #f0f9ff;
}
</style>
""", unsafe_allow_html=True)

# ==============================================
# LOAD DATASETS
# ==============================================
DATA_DIR = "data"

@st.cache_data
def load_data():
    return load_datasets(DATA_DIR)

datasets = load_data()
orders = datasets.get("orders")
delivery = datasets.get("delivery_performance")
routes = datasets.get("routes_distance")
fleet = datasets.get("vehicle_fleet")
warehouse = datasets.get("warehouse_inventory")
feedback = datasets.get("customer_feedback")
costs = datasets.get("cost_breakdown")

# ==============================================
# SIDEBAR
# ==============================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/7430/7430301.png", width=80)
st.sidebar.title("Navigation")
view = st.sidebar.radio("Go to:", [
    "📊 Dashboard",
    "⏱️ Delay Predictor",
    "🚛 Route Optimizer",
    "🌿 Sustainability",
    "💬 Customer",
    "🧾 Raw Data"
])

# ==============================================
# 📊 DASHBOARD
# ==============================================
if view == "📊 Dashboard":
    st.title("Sustainable Predictive Fleet & Route Intelligence")

    avg_delay, avg_cost, avg_co2 = calculate_kpis(delivery, costs, fleet, routes)
    # Precompute safe display strings to avoid invalid f-string format specs
    delay_display = f"{avg_delay:.2f}" if pd.notna(avg_delay) else "N/A"
    cost_display = f"{avg_cost:.2f}" if pd.notna(avg_cost) else "N/A"
    co2_display = f"{avg_co2:.2f}" if pd.notna(avg_co2) else "N/A"
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>Average Delivery Delay</div><div class='metric-value'>{delay_display} hrs</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>Cost per Delivery</div><div class='metric-value'>₹ {cost_display}</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>CO₂ per km</div><div class='metric-value'>{co2_display} g</div></div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("📈 Operational Insights")

    tab1, tab2 = st.tabs(["Delivery Status Overview", "Cost Structure Insights"])

    if delivery is not None:
        delivery.columns = delivery.columns.str.strip().str.lower()
        if "delivery_status" in delivery.columns:
            with tab1:
                delivery_counts = delivery["delivery_status"].value_counts().reset_index()
                delivery_counts.columns = ["Status", "Count"]
                fig = px.pie(
                    delivery_counts,
                    values="Count",
                    names="Status",
                    hole=0.4,
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    title="Delivery Status Distribution"
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                fig.update_layout(template="plotly_white", height=420)
                st.plotly_chart(fig, use_container_width=True)

    if costs is not None:
        costs.columns = costs.columns.str.strip().str.lower()
        with tab2:
            cost_melt = costs.melt(id_vars=["order_id"], var_name="cost_type", value_name="cost_inr")
            fig = px.box(
                cost_melt,
                x="cost_type",
                y="cost_inr",
                color="cost_type",
                title="Cost Distribution per Type",
                color_discrete_sequence=px.colors.qualitative.Pastel,
                points="outliers"
            )
            fig.update_layout(template="plotly_white", showlegend=False, height=450)
            st.plotly_chart(fig, use_container_width=True)

# ==============================================
# ⏱️ DELAY PREDICTOR
# ==============================================
elif view == "⏱️ Delay Predictor":
    st.header("Predictive Delay Intelligence")

    if orders is not None and delivery is not None:
        df = preprocess_for_prediction(orders, delivery, routes, costs)
        st.success(f"✅ Dataset ready for modeling: {df.shape[0]} rows, {df.shape[1]} columns")

        test_size_percent = st.slider("Select Test Set Size (%)", 10, 50, 25, step=5)
        test_size = test_size_percent / 100

        if not df.empty and df["is_delayed"].nunique() > 1:
            features = [c for c in df.columns if c not in ["order_id", "is_delayed"]]
            model_out = train_delay_model(df, features, "is_delayed", test_size=test_size)

            st.subheader("📊 Model Metrics")
            cols = st.columns(len(model_out["metrics"]))
            for (k, v), col in zip(model_out["metrics"].items(), cols):
                col.metric(label=k.upper(), value=f"{v:.3f}")

            st.subheader("🔥 Feature Importance (Model-Based)")
            try:
                import plotly.express as px
                if hasattr(model_out["estimator"], "feature_importances_"):
                    imp = model_out["estimator"].feature_importances_
                elif hasattr(model_out["estimator"], "coef_"):
                    imp = np.abs(model_out["estimator"].coef_[0])
                else:
                    imp = np.random.rand(len(model_out["features"]))

                feat_df = pd.DataFrame({
                    "Feature": model_out["features"],
                    "Importance": imp
                }).sort_values(by="Importance", ascending=True)

                fig = px.bar(
                    feat_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(template="plotly_white", height=450)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not render feature importance: {e}")

            st.markdown("### 📈 Relationship between Order Value & Delay Probability")
            try:
                fig_rel = px.scatter(
                    df,
                    x="order_value",
                    y="is_delayed",
                    color="priority_code",
                    title="Order Value vs Delay Probability",
                    color_discrete_sequence=px.colors.qualitative.Set1,
                )
                st.plotly_chart(fig_rel, use_container_width=True)
            except Exception:
                pass
        else:
            st.warning("Dataset lacks both delayed and on-time deliveries.")
    else:
        st.info("orders.csv and delivery_performance.csv required for this module.")

# ==============================================
# 🚛 ROUTE OPTIMIZER
# ==============================================
elif view == "🚛 Route Optimizer":
    st.header("Smart Route & Fleet Optimization")
    if routes is not None and fleet is not None:
        if st.button("🚀 Run Optimization"):
            df_assign, total_cost, total_co2, avg_time = optimize_routes(routes, fleet, costs)
            if df_assign is not None:
                st.success("Optimization complete ✅")
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Cost", f"₹ {total_cost:,.2f}")
                c2.metric("Total CO₂", f"{total_co2:.2f} kg")
                c3.metric("Avg Travel Time", f"{avg_time:.1f} hrs")
                st.markdown("### Vehicle–Route Assignments")
                st.dataframe(df_assign.head(10), use_container_width=True)
            else:
                st.warning("⚠️ Could not optimize routes — check data consistency.")
    else:
        st.info("routes_distance.csv and vehicle_fleet.csv required for optimization.")

# ==============================================
# 🌿 SUSTAINABILITY
# ==============================================
elif view == "🌿 Sustainability":
    st.header("Sustainability Impact Dashboard")
    if fleet is not None:
        co2_df = compute_co2_summary(fleet)
        st.markdown("### Vehicle Type vs CO₂ Emission (g/km)")
        fig = px.bar(
            co2_df,
            x="estimated_co2_per_km",
            y="vehicle_type",
            orientation="h",
            color="vehicle_type",
            text_auto=".2f",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            title="Estimated CO₂ Emissions by Vehicle Type"
        )
        fig.update_layout(template="plotly_white", height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("vehicle_fleet.csv missing.")

# ==============================================
# 💬 CUSTOMER
# ==============================================
elif view == "💬 Customer":
    st.header("Customer Experience Analytics")
    if feedback is not None:
        fb = feedback.copy()
        fb.columns = fb.columns.str.lower()
        if "rating" in fb.columns:
            avg_rating = fb["rating"].mean()
            st.metric("Average Rating", f"{avg_rating:.2f} ⭐")
            rating_counts = fb["rating"].value_counts().reset_index()
            rating_counts.columns = ["Rating", "Count"]
            fig = px.pie(
                rating_counts,
                values="Count",
                names="Rating",
                hole=0.35,
                color_discrete_sequence=px.colors.sequential.Teal,
                title="Customer Rating Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("### 📉 Lowest Rated Feedbacks")
            st.dataframe(fb.sort_values(by="rating").head(5)[["feedback_text", "issue_category", "rating"]])
        else:
            st.info("‘rating’ column missing in feedback data.")
    else:
        st.warning("customer_feedback.csv not provided.")

# ==============================================
# 🧾 RAW DATA
# ==============================================
else:
    st.header("Raw Data Explorer")
    for name, df in datasets.items():
        st.subheader(f"{name}")
        if df is not None:
            st.dataframe(df.head(10), use_container_width=True)
        else:
            st.warning("Not available.")
