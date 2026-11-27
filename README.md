# Website-Traffic-Sources
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. DATA GENERATION / LOADING
# ==========================================
# Replace this block with `df = pd.read_csv("website_traffic.csv")` if using a GA4 / Kaggle CSV.
np.random.seed(42)
dates = pd.date_range(start="2026-05-01", periods=180, freq="D")

channels = {
    "Organic Search": {"base": 1400, "growth": 3.5, "bounce": 0.36, "duration": 165, "cvr": 0.032},
    "Paid Search":    {"base": 850,  "growth": 1.2, "bounce": 0.44, "duration": 115, "cvr": 0.041},
    "Social Media":   {"base": 650,  "growth": 2.0, "bounce": 0.58, "duration": 75,  "cvr": 0.015},
    "Direct":         {"base": 500,  "growth": 0.8, "bounce": 0.32, "duration": 190, "cvr": 0.038},
    "Email":          {"base": 320,  "growth": 1.0, "bounce": 0.28, "duration": 210, "cvr": 0.055},
    "Referral":       {"base": 240,  "growth": 0.6, "bounce": 0.39, "duration": 145, "cvr": 0.029},
}

records = []
for day_idx, date in enumerate(dates):
    is_weekend = 1 if date.weekday() >= 5 else 0
    weekend_factor = 0.82 if is_weekend else 1.05

    for channel, params in channels.items():
        # Simulate traffic trend, weekday seasonality, and random campaign spikes
        spike = np.random.choice([1.0, 1.45], p=[0.93, 0.07])
        sessions = int(
            (params["base"] + params["growth"] * day_idx)
            * weekend_factor
            * spike
            * np.random.uniform(0.88, 1.12)
        )
        users = int(sessions * np.random.uniform(0.76, 0.88))
        pages_per_session = round(np.random.uniform(1.8, 4.5) * (1 - params["bounce"] * 0.5), 2)
        bounce_rate = round(np.clip(params["bounce"] + np.random.normal(0, 0.03), 0.15, 0.85), 3)
        avg_session_sec = round(max(25, params["duration"] + np.random.normal(0, 18)), 1)
        conversions = int(sessions * params["cvr"] * np.random.uniform(0.85, 1.15))

        records.append({
            "Date": date,
            "Day_of_Week": date.day_name(),
            "Is_Weekend": is_weekend,
            "Traffic_Source": channel,
            "Sessions": sessions,
            "Unique_Users": users,
            "Pages_Per_Session": pages_per_session,
            "Bounce_Rate": bounce_rate,
            "Avg_Session_Duration_Sec": avg_session_sec,
            "Conversions": conversions,
        })

df = pd.DataFrame(records)

# ==========================================
# 2. CHANNEL KPI SUMMARY
# ==========================================
df["Conversion_Rate (%)"] = round((df["Conversions"] / df["Sessions"]) * 100, 2)
df["Engagement_Score"] = round(
    (1 - df["Bounce_Rate"]) * df["Pages_Per_Session"] * (df["Avg_Session_Duration_Sec"] / 60),
    2,
)

channel_summary = (
    df.groupby("Traffic_Source", as_index=False)
    .agg(
        Total_Sessions=("Sessions", "sum"),
        Total_Users=("Unique_Users", "sum"),
        Avg_Bounce_Rate=("Bounce_Rate", "mean"),
        Avg_Duration_Sec=("Avg_Session_Duration_Sec", "mean"),
        Total_Conversions=("Conversions", "sum"),
        Avg_CVR_Pct=("Conversion_Rate (%)", "mean"),
    )
    .sort_values(by="Total_Sessions", ascending=False)
)

channel_summary["Traffic_Share (%)"] = round(
    (channel_summary["Total_Sessions"] / channel_summary["Total_Sessions"].sum()) * 100, 2
)
channel_summary["Avg_Bounce_Rate"] = round(channel_summary["Avg_Bounce_Rate"] * 100, 2)
channel_summary["Avg_Duration_Sec"] = round(channel_summary["Avg_Duration_Sec"], 1)
channel_summary["Avg_CVR_Pct"] = round(channel_summary["Avg_CVR_Pct"], 2)

print("--- Website Traffic Performance by Acquisition Channel ---")
print(channel_summary.to_string(index=False))

# ==========================================
# 3. EXPLORATORY VISUALIZATIONS (PLOTLY)
# ==========================================
# A. Stacked Area Chart: Daily Traffic Trend by Source
fig1 = px.area(
    df,
    x
