from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SokoPulse | Kenya Food Price Alert", layout="wide")

BASE_DIR = Path(__file__).resolve().parent  # the data/ folder
DATA_FILE = BASE_DIR / "raw" / "KEN_Food_Prices_Analysis_Ready_2007_2026.csv"
MODEL_DIR = BASE_DIR / "Models"

# Must match the order used in Main.ipynb
FEATURES = [
    "c_maize_fao_lag1", "c_maize_fao_lag3", "c_maize_fao_lag12", "c_maize_fao_roll3_mean",
    "maize_fao_volatility_pct", "c_beans_lag1", "c_beans_roll3_mean",
    "c_food_price_index_lag1", "month_sin", "month_cos", "year",
    "lat", "lon", "region_enc", "zone_enc", "mkt_enc",
]


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_DIR / "cc_rf_model"), joblib.load(MODEL_DIR / "scaler")


def next_month_rows(df):
    """Build one forecast row per market for the month after its last record."""
    rows = []
    for _, g in df.groupby("mkt_name"):
        if len(g) < 12:
            continue
        last = g.iloc[-1]
        date = last["price_date"] + pd.DateOffset(months=1)
        row = last.copy()
        row["price_date"] = date
        row["year"] = date.year
        row["month_sin"] = np.sin(2 * np.pi * date.month / 12)
        row["month_cos"] = np.cos(2 * np.pi * date.month / 12)
        maize = g["c_maize_fao"]
        row["c_maize_fao_lag1"] = maize.iloc[-1]
        row["c_maize_fao_lag3"] = maize.iloc[-3]
        row["c_maize_fao_lag12"] = maize.iloc[-12]
        row["c_maize_fao_roll3_mean"] = maize.iloc[-3:].mean()
        row["c_beans_lag1"] = g["c_beans"].iloc[-1]
        row["c_beans_roll3_mean"] = g["c_beans"].iloc[-3:].mean()
        row["c_food_price_index_lag1"] = g["c_food_price_index"].iloc[-1]
        # Volatility is unknown for a future month, so the last value is carried forward
        row["c_maize_fao"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data
def load_predictions():
    df = pd.read_csv(DATA_FILE, parse_dates=["price_date"])
    df = df.sort_values(["mkt_name", "price_date"]).reset_index(drop=True)
    # Same codes as LabelEncoder (alphabetical order)
    for col, enc in [("region", "region_enc"), ("market_zone", "zone_enc"), ("mkt_name", "mkt_enc")]:
        df[enc] = pd.Categorical(df[col]).codes

    full = pd.concat([df, next_month_rows(df)], ignore_index=True)
    full["is_forecast"] = full.index >= len(df)
    full = full.dropna(subset=FEATURES).copy()

    model, scaler = load_artifacts()
    X = scaler.transform(full[FEATURES])
    full["spike_prob"] = model.predict_proba(X)[:, list(model.classes_).index(1)]
    change = (full["c_maize_fao"] / full["c_maize_fao_lag1"] - 1) * 100
    full["actual_spike"] = change >= 5
    return df, full


missing = [p for p in (DATA_FILE, MODEL_DIR / "cc_rf_model", MODEL_DIR / "scaler") if not p.exists()]
if missing:
    st.error("Missing files: " + ", ".join(str(p) for p in missing))
    st.stop()

history, preds = load_predictions()
forecast = preds[preds["is_forecast"]]

st.title("SokoPulse")
st.write("Early warning for maize price jumps of 5% or more in a month across Kenyan markets.")

with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(history["region"].dropna().unique()))
    threshold = st.slider("Alert when spike probability is at least", 0.10, 0.90, 0.50, 0.05)

view = forecast[forecast["region"].isin(regions)] if regions else forecast
if view.empty:
    st.info("No forecasts for this selection. Choose another region.")
    st.stop()

alerts = view[view["spike_prob"] >= threshold]
c1, c2, c3 = st.columns(3)
c1.metric("Markets on alert", f"{len(alerts)} of {len(view)}")
c2.metric("Average spike probability", f"{view['spike_prob'].mean():.0%}")
c3.metric("Latest price data", history["price_date"].max().strftime("%b %Y"))

overview, market_tab = st.tabs(["National overview", "Market detail"])

with overview:
    left, right = st.columns([3, 2])
    with left:
        fig = px.scatter_map(
            view, lat="lat", lon="lon", color="spike_prob", hover_name="mkt_name",
            hover_data={"region": True, "spike_prob": ":.0%", "lat": False, "lon": False},
            color_continuous_scale=["#2e7d5b", "#f2b134", "#b3261e"], range_color=(0, 1),
            zoom=4.8, height=520, map_style="carto-positron",
            labels={"spike_prob": "Spike probability"},
        )
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Highest risk next month")
        table = view.sort_values("spike_prob", ascending=False)[
            ["mkt_name", "region", "price_date", "spike_prob"]
        ]
        table = table.assign(price_date=table["price_date"].dt.strftime("%b %Y"))
        table.columns = ["Market", "Region", "Forecast month", "Spike probability"]
        st.dataframe(
            table, hide_index=True, width="stretch", height=420,
            column_config={"Spike probability": st.column_config.ProgressColumn(
                format="percent", min_value=0.0, max_value=1.0)},
        )
        st.download_button("Download forecasts", table.to_csv(index=False),
                           "sokopulse_forecasts.csv", "text/csv")

with market_tab:
    market = st.selectbox("Market", sorted(view["mkt_name"].unique()))
    rows = preds[preds["mkt_name"] == market]
    months = rows["price_date"].sort_values(ascending=False)
    month = st.selectbox(
        "Month", months,
        format_func=lambda d: d.strftime("%B %Y") + (" (forecast)" if d == months.iloc[0] else ""),
    )
    row = rows[rows["price_date"] == month].iloc[0]
    prob = row["spike_prob"]

    if prob >= threshold:
        st.error(f"Spike alert: {prob:.0%} probability in {market}.")
    else:
        st.success(f"No alert: {prob:.0%} probability in {market}.")

    a, b, c = st.columns(3)
    a.metric("Previous month maize price (KES)", f"{row['c_maize_fao_lag1']:,.2f}")
    b.metric("3-month average (KES)", f"{row['c_maize_fao_roll3_mean']:,.2f}")
    if row["is_forecast"]:
        c.metric("What happened", "Not yet known")
    else:
        c.metric("What happened", "Spike" if row["actual_spike"] else "No spike")

    past = history[history["mkt_name"] == market]
    fig = px.line(past, x="price_date", y="c_maize_fao",
                  labels={"price_date": "", "c_maize_fao": "Maize price (KES)"},
                  title=f"Maize price history, {market}")
    spikes = rows[rows["actual_spike"]]
    fig.add_scatter(x=spikes["price_date"], y=spikes["c_maize_fao"], mode="markers",
                    marker=dict(color="#b3261e", size=7), name="Spike month")
    st.plotly_chart(fig, width="stretch")

st.caption("Random Forest model. Treat alerts as a prompt to check the market, not as a certainty.")