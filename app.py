import json
from datetime import date, time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="EV Charging Demand", page_icon="⚡", layout="wide")

FEATURES = ['Location', 'TimeOfDay', 'ChargerCompany', 'ChargerType', 'Hour', 'DayOfWeek', 'Month',
            'DayOfMonth', 'IsWeekend', 'HourSin', 'HourCos', 'UserPrevSessions', 'UserPrevAvgDemand',
            'HoursSinceUserLast', 'ChargerPrevSessions', 'ChargerPrevAvgDemand', 'LocationHourPrevAvgDemand']
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def time_of_day(h):
    if 5 <= h < 12: return "Morning"
    if 12 <= h < 17: return "Afternoon"
    if 17 <= h < 21: return "Evening"
    return "Night"


@st.cache_data
def load_data():
    d = pd.read_csv("charging_features.csv", parse_dates=["Start", "End"])
    d["Date"] = d["Start"].dt.normalize()
    return d


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def read_csv(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


df = load_data()
reg_model = load_model("best_regressor.pkl")
clf_model = load_model("best_classifier.pkl")
threshold = json.load(open("threshold.json"))["threshold"]

# ---------------- sidebar filters ----------------
st.sidebar.title("Filters")
locs = sorted(df["Location"].unique())
locations = st.sidebar.multiselect("Location", locs, default=locs)
types = st.sidebar.multiselect("Charger type", sorted(df["ChargerType"].unique()),
                               default=sorted(df["ChargerType"].unique()))
comps = st.sidebar.multiselect("Charger company", sorted(df["ChargerCompany"].unique()),
                               default=sorted(df["ChargerCompany"].unique()))
d_min, d_max = df["Date"].min().date(), df["Date"].max().date()
dates = st.sidebar.date_input("Date range", (d_min, d_max), min_value=d_min, max_value=d_max)
if len(dates) != 2:
    st.stop()

mask = (df["Location"].isin(locations) & df["ChargerType"].isin(types) & df["ChargerCompany"].isin(comps)
        & df["Date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1])))
fdf = df[mask]

st.title("EV Charging Demand Prediction and Usage Pattern Analysis")
if fdf.empty:
    st.warning("No sessions match these filters.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Time patterns", "Predict", "Model performance", "Feature importance"])

# ---------------- overview ----------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions", f"{len(fdf):,}")
    c2.metric("Total energy (kWh)", f"{fdf['Demand'].sum():,.0f}")
    c3.metric("Avg demand per session", f"{fdf['Demand'].mean():.1f}")
    c4.metric("Active chargers", f"{fdf['ChargerID'].nunique():,}")

    a, b = st.columns(2)
    by_loc = fdf.groupby("Location")["Demand"].agg(sessions="count", avg="mean")
    a.subheader("Sessions by location")
    a.bar_chart(by_loc["sessions"].sort_values(ascending=False))
    b.subheader("Average demand by location (kWh)")
    b.bar_chart(by_loc["avg"].sort_values(ascending=False))

    a, b = st.columns(2)
    a.subheader("Average demand by charger type")
    a.bar_chart(fdf.groupby("ChargerType")["Demand"].mean())
    b.subheader("Average demand by charger company")
    b.bar_chart(fdf.groupby("ChargerCompany")["Demand"].mean())

    st.subheader("Charger utilisation")
    util = fdf.groupby("ChargerID")["Demand"].agg(sessions="count", total_kwh="sum").sort_values("total_kwh")
    a, b = st.columns(2)
    a.write("Most used chargers")
    a.dataframe(util.tail(10).iloc[::-1])
    b.write("Least used chargers")
    b.dataframe(util.head(10))

# ---------------- time patterns ----------------
with tab2:
    st.subheader("Daily total demand (kWh)")
    st.line_chart(fdf.groupby("Date")["Demand"].sum())
    a, b = st.columns(2)
    a.subheader("Sessions by start hour")
    a.bar_chart(fdf.groupby("Hour")["Demand"].count())
    b.subheader("Average demand by start hour")
    b.line_chart(fdf.groupby("Hour")["Demand"].mean())

    st.subheader("Sessions by weekday and hour")
    heat = fdf.pivot_table(index="DayOfWeek", columns="Hour", values="Demand", aggfunc="count").fillna(0)
    heat.index = [DAYS[i] for i in heat.index]
    st.dataframe(heat.style.background_gradient(cmap="YlGnBu", axis=None))

    st.subheader("Demand forecast (daily total, last 60 days)")
    fc = read_csv("forecast_test.csv")
    if fc is not None:
        st.line_chart(fc.set_index(fc.columns[0]))

# ---------------- predict ----------------
with tab3:
    st.subheader("Predict demand for a new charging session")
    c1, c2, c3 = st.columns(3)
    location = c1.selectbox("Location", sorted(df["Location"].unique()))
    charger_id = c2.selectbox("Charger ID", sorted(df.loc[df["Location"] == location, "ChargerID"].unique()))
    user_id = c3.number_input("User ID (-1 = new user)", min_value=-1, value=-1, step=1)
    c4, c5 = st.columns(2)
    start_date = c4.date_input("Start date", date(2022, 10, 3))
    start_time = c5.time_input("Start time", time(18, 30))

    crow = df[df["ChargerID"] == charger_id].iloc[-1]
    st.write(f"Charger type: **{int(crow['ChargerType'])}**, company: **{int(crow['ChargerCompany'])}**")

    g_mean = df["Demand"].mean()
    c_hist = df[df["ChargerID"] == charger_id]["Demand"]
    u_hist = df[df["UserID"] == user_id]
    lh = df[(df["Location"] == location) & (df["Hour"] == start_time.hour)]["Demand"]
    hours_since = -1.0
    if user_id >= 0 and not u_hist.empty:
        hours_since = (pd.Timestamp.combine(start_date, start_time) - u_hist["Start"].max()).total_seconds() / 3600

    row = pd.DataFrame([{
        "Location": location, "TimeOfDay": time_of_day(start_time.hour),
        "ChargerCompany": int(crow["ChargerCompany"]), "ChargerType": int(crow["ChargerType"]),
        "Hour": start_time.hour, "DayOfWeek": start_date.weekday(), "Month": start_date.month,
        "DayOfMonth": start_date.day, "IsWeekend": int(start_date.weekday() >= 5),
        "HourSin": np.sin(2 * np.pi * start_time.hour / 24), "HourCos": np.cos(2 * np.pi * start_time.hour / 24),
        "UserPrevSessions": len(u_hist),
        "UserPrevAvgDemand": u_hist["Demand"].mean() if not u_hist.empty else g_mean,
        "HoursSinceUserLast": hours_since,
        "ChargerPrevSessions": len(c_hist),
        "ChargerPrevAvgDemand": c_hist.mean() if len(c_hist) else g_mean,
        "LocationHourPrevAvgDemand": lh.mean() if len(lh) else g_mean,
    }])[FEATURES]

    if st.button("Predict", type="primary"):
        kwh = float(reg_model.predict(row)[0])
        p_high = float(clf_model.predict_proba(row)[0, 1])
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted demand", f"{kwh:.1f} kWh")
        m2.metric("Probability of high demand", f"{p_high:.0%}")
        m3.metric("Category", "High demand" if p_high >= 0.5 else "Normal demand")
        st.caption(f"High demand means at least {threshold:.1f} kWh (median of training sessions).")

# ---------------- model performance ----------------
with tab4:
    st.subheader("Regression models")
    r = read_csv("regression_results.csv")
    if r is not None:
        st.dataframe(r)
        st.bar_chart(r.set_index("Model")["R2"])
    st.subheader("Classification models (High vs Normal demand)")
    c = read_csv("classification_results.csv")
    if c is not None:
        st.dataframe(c)
        st.bar_chart(c.set_index("Model")[["Accuracy", "F1", "ROC_AUC"]])
    st.info("Duration is not used as a feature because it is only known after a session ends (data leakage).")

# ---------------- importance ----------------
with tab5:
    a, b = st.columns(2)
    for col, f, title in [(a, "importance_regression.csv", "Regression"),
                          (b, "importance_classification.csv", "Classification")]:
        col.subheader(title)
        imp = read_csv(f)
        if imp is not None:
            col.bar_chart(imp.head(12).set_index("Feature")["Importance"])
