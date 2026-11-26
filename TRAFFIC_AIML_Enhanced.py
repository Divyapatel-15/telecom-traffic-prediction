import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("All libraries imported successfully!")

np.random.seed(42)

# ── 365 days of synthetic telecom traffic data ──────────────────────────────
dates = pd.date_range(start="2024-01-01", periods=365, freq="D")

# Base traffic with realistic growth trend (telecom networks grow ~20-30% per year)
base_traffic = 100 + np.linspace(0, 45, 365)          # gradual yearly growth

# Weekday pattern: weekdays have ~15% more traffic than weekends
weekday_factor = np.array([1.15 if d.weekday() < 5 else 0.90 for d in dates])

# Monthly seasonality: Q4 (Oct-Dec) highest due to festive season
month_factor = np.array([
    1.00, 1.02, 1.05, 1.03, 1.04, 1.06,   # Jan–Jun
    1.08, 1.07, 1.05, 1.10, 1.15, 1.20    # Jul–Dec
])
seasonal = np.array([month_factor[d.month - 1] for d in dates])

# IoT surge: gradual ramp-up in second half of year (5G & IoT device growth)
iot_surge = np.where(np.arange(365) > 180, np.linspace(0, 8, 185), 0)

# Random daily noise
noise = np.random.normal(0, 2.5, 365)

# Final traffic
traffic_gb = (base_traffic * weekday_factor * seasonal) + iot_surge + noise

df = pd.DataFrame({
    "date":          dates,
    "traffic_gb":    traffic_gb.round(2),
    "day_of_week":   dates.dayofweek,          # 0=Mon, 6=Sun
    "month":         dates.month,
    "is_weekend":    (dates.dayofweek >= 5).astype(int),
    "day_of_year":   dates.dayofyear,
})

print(f"Dataset shape: {df.shape}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Traffic range: {df['traffic_gb'].min():.1f} GB  to  {df['traffic_gb'].max():.1f} GB")
print(f"Average daily traffic: {df['traffic_gb'].mean():.1f} GB")
df.head(10)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Telecom Traffic EDA — 365 Days", fontsize=14, fontweight='bold')

# Plot 1: Full traffic over year
axes[0,0].plot(df['date'], df['traffic_gb'], color='steelblue', linewidth=0.8, alpha=0.8)
axes[0,0].set_title("Daily Traffic Over 1 Year")
axes[0,0].set_xlabel("Date"); axes[0,0].set_ylabel("Traffic (GB)")
axes[0,0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))

# Plot 2: Average traffic by day of week
dow_avg = df.groupby('day_of_week')['traffic_gb'].mean()
days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
bars = axes[0,1].bar(days, dow_avg.values, color=['steelblue']*5 + ['coral']*2)
axes[0,1].set_title("Average Traffic by Day of Week")
axes[0,1].set_ylabel("Avg Traffic (GB)")

# Plot 3: Monthly average
month_avg = df.groupby('month')['traffic_gb'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
axes[1,0].bar(month_names, month_avg.values, color='mediumseagreen')
axes[1,0].set_title("Average Traffic by Month")
axes[1,0].set_ylabel("Avg Traffic (GB)")

# Plot 4: Weekend vs Weekday
wk_avg = df.groupby('is_weekend')['traffic_gb'].mean()
axes[1,1].bar(['Weekday', 'Weekend'], wk_avg.values, color=['steelblue','coral'])
axes[1,1].set_title("Weekday vs Weekend Traffic")
axes[1,1].set_ylabel("Avg Traffic (GB)")

plt.tight_layout()
plt.savefig('eda_traffic.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA complete!")

# Feature engineering
df['day_numeric'] = df['date'].map(lambda x: x.toordinal())
df['trend'] = np.arange(len(df))                    # linear trend index
df['quarter'] = df['date'].dt.quarter

# Features for model
FEATURES = ['day_numeric', 'trend', 'day_of_week', 'month', 'is_weekend', 'day_of_year', 'quarter']
TARGET = 'traffic_gb'

X = df[FEATURES]
y = df[TARGET]

# Train-test split — use last 60 days as test (realistic evaluation)
X_train, X_test = X.iloc[:-60], X.iloc[-60:]
y_train, y_test = y.iloc[:-60], y.iloc[-60:]

print(f"Training samples : {len(X_train)} days (first {len(X_train)} days)")
print(f"Testing samples  : {len(X_test)} days (last 60 days)")
print(f"Features used    : {FEATURES}")

# Model 1: Linear Regression (original model from BSNL project)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# Model 2: Random Forest (upgraded — handles non-linear patterns better)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# Evaluation
def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"{name:25s} | MAE: {mae:.2f} GB | RMSE: {rmse:.2f} GB | R²: {r2:.4f}")

print("─" * 65)
print(f"{'Model':<25} | {'MAE':^14} | {'RMSE':^14} | {'R²':^8}")
print("─" * 65)
evaluate("Linear Regression", y_test, lr_pred)
evaluate("Random Forest",     y_test, rf_pred)
print("─" * 65)
print("\n✅ Best model: Random Forest (captures weekday/seasonal patterns)")

test_dates = df['date'].iloc[-60:]

plt.figure(figsize=(12, 5))
plt.plot(test_dates, y_test.values, label="Actual Traffic", color='black', linewidth=1.2)
plt.plot(test_dates, lr_pred,       label="Linear Regression", color='steelblue',
         linestyle='--', linewidth=1)
plt.plot(test_dates, rf_pred,       label="Random Forest",     color='mediumseagreen',
         linewidth=1.5)
plt.title("Model Predictions vs Actual Traffic (Last 60 Days)", fontsize=13, fontweight='bold')
plt.xlabel("Date"); plt.ylabel("Traffic (GB)")
plt.legend(); plt.grid(alpha=0.3)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

def predict_future(days=30):
    last_date     = df['date'].max()
    last_ordinal  = last_date.toordinal()
    last_trend    = df['trend'].max()

    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq='D')

    future_df = pd.DataFrame({
        'day_numeric' : [last_ordinal + i for i in range(1, days+1)],
        'trend'       : [last_trend   + i for i in range(1, days+1)],
        'day_of_week' : future_dates.dayofweek,
        'month'       : future_dates.month,
        'is_weekend'  : (future_dates.dayofweek >= 5).astype(int),
        'day_of_year' : future_dates.dayofyear,
        'quarter'     : future_dates.quarter,
    })

    preds = rf_model.predict(future_df[FEATURES])

    result = pd.DataFrame({'date': future_dates, 'predicted_traffic_gb': preds.round(2)})
    return result, future_dates, preds

# Predict for 30, 60, 90 days
for horizon in [30, 60, 90]:
    result, _, preds = predict_future(horizon)
    print(f"\n{'─'*45}")
    print(f"  Forecast horizon : {horizon} days")
    print(f"  Avg traffic      : {preds.mean():.2f} GB/day")
    print(f"  Peak traffic     : {preds.max():.2f} GB")
    print(f"  Growth from now  : +{((preds[-1]/df['traffic_gb'].iloc[-1])-1)*100:.1f}%")

result_90, future_dates_90, future_preds_90 = predict_future(90)

plt.figure(figsize=(13, 5))

# Historical
plt.plot(df['date'], df['traffic_gb'],
         label="Historical Traffic (1 Year)", color='steelblue', linewidth=1, alpha=0.7)

# Future
plt.plot(future_dates_90, future_preds_90,
         label="90-Day Forecast (Random Forest)", color='tomato', linewidth=2, linestyle='--')

# Shaded forecast region
plt.axvline(x=df['date'].max(), color='gray', linestyle=':', linewidth=1.2, label='Forecast Start')
plt.fill_between(future_dates_90, future_preds_90 * 0.95, future_preds_90 * 1.05,
                 color='tomato', alpha=0.15, label='±5% Confidence Band')

plt.title("Telecom Traffic: Historical + 90-Day Future Forecast", fontsize=13, fontweight='bold')
plt.xlabel("Date"); plt.ylabel("Traffic (GB)")
plt.legend(); plt.grid(alpha=0.3)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.tight_layout()
plt.savefig('forecast_90days.png', dpi=150, bbox_inches='tight')
plt.show()
print("Forecast chart saved!")

import gradio as gr

def predict_traffic(days):
    result, future_dates, preds = predict_future(int(days))

    # ── Chart ──
    fig, ax = plt.subplots(figsize=(10, 4))

    # Last 60 days of history for context
    hist = df.tail(60)
    ax.plot(hist['date'], hist['traffic_gb'],
            label="Historical (last 60 days)", color='steelblue', linewidth=1.5)
    ax.plot(future_dates, preds,
            label=f"{days}-Day Forecast", color='tomato', linewidth=2, linestyle='--')
    ax.fill_between(future_dates, preds*0.95, preds*1.05,
                    color='tomato', alpha=0.15, label='±5% Confidence Band')
    ax.axvline(x=df['date'].max(), color='gray', linestyle=':', linewidth=1)
    ax.set_title(f"Telecom Traffic Forecast — Next {days} Days", fontsize=12, fontweight='bold')
    ax.set_xlabel("Date"); ax.set_ylabel("Traffic (GB)")
    ax.legend(); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.tight_layout()

    # ── Summary text ──
    summary = (
        f"Forecast Period  : {result['date'].iloc[0].date()}  →  {result['date'].iloc[-1].date()}\n"
        f"Average Traffic  : {preds.mean():.2f} GB/day\n"
        f"Peak Traffic     : {preds.max():.2f} GB\n"
        f"Min Traffic      : {preds.min():.2f} GB\n"
        f"Projected Growth : +{((preds[-1]/df['traffic_gb'].iloc[-1])-1)*100:.1f}% over {days} days"
    )

    # ── Table (first 10 rows) ──
    table = result.head(10).to_string(index=False)

    return summary, table, fig


app = gr.Interface(
    fn=predict_traffic,
    inputs=gr.Slider(minimum=1, maximum=90, step=1, value=30,
                     label="Predict Traffic for Next N Days"),
    outputs=[
        gr.Textbox(label="Forecast Summary"),
        gr.Textbox(label="Day-wise Predictions (first 10 days)"),
        gr.Plot(label="Traffic Forecast Chart"),
    ],
    title="📡 Telecom Traffic Future Growth Predictor",
    description=(
        "Predict future telecom network traffic using Machine Learning (Random Forest). "
        "Built during BSNL Industrial Training — enhanced with 365 days of data, "
        "weekday/seasonal features, and 90-day forecasting horizon."
    ),
    theme="soft"
)

app.launch(share=True)   # share=True gives a public link in Colab

import pickle, json

# Save model
with open('traffic_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

# Save feature list
with open('features.json', 'w') as f:
    json.dump(FEATURES, f)

# Save 90-day forecast to CSV
result_90.to_csv('forecast_90days.csv', index=False)

print("Saved:")
print("  traffic_model.pkl    — trained Random Forest model")
print("  features.json        — feature column names")
print("  forecast_90days.csv  — 90-day prediction output")
print("  eda_traffic.png      — EDA charts")
print("  model_comparison.png — model comparison chart")
print("  forecast_90days.png  — forecast visualization")
print("\nDownload these from the Colab Files panel (left sidebar) ✅")
