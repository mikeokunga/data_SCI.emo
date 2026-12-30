import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.express as px

st.set_page_config(page_title="SokoPulse | Kenya Food Price Alert", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("Models/cc_rf_model")
    scaler = joblib.load("Models/scaler")
    return model, scaler


BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "Models" / "cc_rf_model")
    scaler = joblib.load(BASE_DIR / "Models" / "scaler")
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv("KEN_Food_Prices_Analysis_Ready_2007_2026.csv")
    df["price_date"] = pd.to_datetime(df["price_date"])
    df = df.sort_values(["mkt_name", "price_date"]).reset_index(drop=True)
    # Match exact LabelEncoder alphabetical ordering used during training
    df["region_enc"] = df["region"].astype("category").cat.codes
    df["zone_enc"] = df["market_zone"].astype("category").cat.codes
    df["mkt_enc"] = df["mkt_name"].astype("category").cat.codes
    return df

model, scaler = load_artifacts()
df = load_data()

FEATURE_COLS = [
    "c_maize_fao_lag1", "c_maize_fao_lag3", "c_maize_fao_lag12", "c_maize_fao_roll3_mean",
    "maize_fao_volatility_pct", "c_beans_lag1", "c_beans_roll3_mean",
    "c_food_price_index_lag1", "month_sin", "month_cos", "year",
    "lat", "lon", "region_enc", "zone_enc", "mkt_enc"
]

st.title("SokoPulse: Maize Price Spike Early-Warning System")
st.caption("Powered by World Bank Kenya Food Prices Dataset (2007–2026) | Model: Random Forest (93% Accuracy, 0.91 Spike Precision)")

# Sidebar inputs
st.sidebar.header("Select Market & Forecast Window")
selected_market = st.sidebar.selectbox("Market", sorted(df["mkt_name"].unique()))
mkt_df = df[df["mkt_name"] == selected_market].copy()
latest = mkt_df.iloc[-1]

st.sidebar.markdown(f"**Region:** {latest['region']}")
st.sidebar.markdown(f"**Zone:** {latest['market_zone']}")
st.sidebar.markdown(f"**Latest Recorded Date:** {latest['price_date'].strftime('%b %Y')}")

# Optional user overrides for "what-if" scenario testing
st.sidebar.subheader("Scenario Inputs (Defaults = Latest)")
lag1_maize = st.sidebar.number_input("Last Month Maize Price (KES/kg)", value=float(round(latest["c_maize_fao"], 2)))
volatility_pct = st.sidebar.slider("Intra-Month Volatility (%)", 0.0, 40.0, float(round(latest["maize_fao_volatility_pct"], 2)))
forecast_month = st.sidebar.selectbox("Target Month", list(range(1, 13)), index=int(latest["month"] % 12))
forecast_year = st.sidebar.number_input("Target Year", value=int(latest["year"]), min_value=2026, max_value=2030)

# Build feature vector matching training order
input_row = pd.DataFrame([{
    "c_maize_fao_lag1": lag1_maize,
    "c_maize_fao_lag3": latest["c_maize_fao_lag3"],
    "c_maize_fao_lag12": latest["c_maize_fao_lag12"],
    "c_maize_fao_roll3_mean": latest["c_maize_fao_roll3_mean"],
    "maize_fao_volatility_pct": volatility_pct,
    "c_beans_lag1": latest["c_beans_lag1"],
    "c_beans_roll3_mean": latest["c_beans_roll3_mean"],
    "c_food_price_index_lag1": latest["c_food_price_index_lag1"],
    "month_sin": np.sin(2 * np.pi * forecast_month / 12),
    "month_cos": np.cos(2 * np.pi * forecast_month / 12),
    "year": forecast_year,
    "lat": latest["lat"],
    "lon": latest["lon"],
    "region_enc": latest["region_enc"],
    "zone_enc": latest["zone_enc"],
    "mkt_enc": latest["mkt_enc"],
}])[FEATURE_COLS]

# Predict
X_scaled = scaler.transform(input_row)
pred_class = int(model.predict(X_scaled)[0])
pred_proba = float(model.predict_proba(X_scaled)[0][1])

# Top KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest Maize Price", f"{latest['c_maize_fao']:.2f} KES/kg")
col2.metric("Latest Beans Price", f"{latest['c_beans']:.2f} KES/kg")
col3.metric("Spike Probability", f"{pred_proba * 100:.1f}%")
if pred_class == 1:
    col4.error("ALERT: Spike >= 5%")
else:
    col4.success("NORMAL / STABLE")

# Historical trend chart
st.subheader(f"Historical Maize & Beans Price Trend — {selected_market}")
fig = px.line(
    mkt_df,
    x="price_date",
    y=["c_maize_fao", "c_beans"],
    labels={"value": "Price (KES/kg)", "price_date": "Date", "variable": "Commodity"},
)
fig.for_each_trace(lambda t: t.update(name="Maize (1 kg)" if t.name == "c_maize_fao" else "Beans (1 kg)"))
st.plotly_chart(fig, use_container_width=True)

# Market Map Snapshot (latest month across all 233 markets)
st.subheader("Kenya Markets Overview (Latest Month Maize Prices)")
latest_all = df[df["price_date"] == df["price_date"].max()]
map_fig = px.scatter_map(    
    latest_all,
    lat="lat",
    lon="lon",
    color="c_maize_fao",
    size="c_maize_fao",
    hover_name="mkt_name",
    hover_data={"region": True, "market_zone": True, "c_maize_fao": ":.2f"},
    color_continuous_scale="YlOrRd",
    zoom=5,
    center={"lat": 0.5, "lon": 37.9},
    map_style="open-street-map",
    height=450,
)
st.plotly_chart(map_fig, use_container_width=True)