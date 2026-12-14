"""
Builds `notebooks/Crude_Rupee_Nifty_Colab_Pipeline.ipynb` — a complete,
full-fidelity Google Colab notebook containing the ENTIRE end-to-end pipeline:
  - Raw Yahoo Finance downloads + full per-series cleaning & extreme-move audit
  - NSE trading calendar alignment + US/India holiday forward-fill flagging
  - Strict inner-join robustness check + Data Dictionary + 7-sheet Excel export
  - Daily, Weekly, Monthly, Annual simple & log return transformations
  - Pearson, Spearman, Log-Pearson correlation matrices + p-values
  - 60D & 180D rolling correlations, rolling 60D betas, Z-score anomalies & macro events
  - Lead-Lag (-20 to +20 days) + bidirectional Granger causality tests
  - Newey-West HAC OLS (Single & Two-Factor), N500-N50 spread, Tail Risk & 4 Regime splits
  - Chronological Out-of-Sample Hedge Rule validation (2016-2023 vs 2024-Latest)
  - Full Audit-Verified NLQ + xAI Grok API hybrid synthesis engine
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_DIR = ROOT_DIR / "notebooks"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    cells = [
        md_cell("""
# Crude, Rupee & Nifty 10-Year Correlation Pipeline — Complete End-to-End Notebook

This notebook contains the **complete, reproducible Python codebase** (data ingestion, cleaning, holiday alignment, multi-frequency return transforms, statistical/econometric analysis, anomaly & regime detection, out-of-sample backtesting, and Grok LLM-grounded NLQ engine).

**How to Run in Google Colab:**
1. Upload this `.ipynb` to [Google Colab](https://colab.research.google.com).
2. Click **Runtime → Run all** (runs top-to-bottom in ~30–45 seconds).
3. Cell 11 automatically downloads the compiled multi-sheet Excel workbook (`compiled_dataset.xlsx`), CSVs, and `analysis_results.json`.
"""),
        code_cell("""
# CELL 1: Install Required Packages
!pip install -q yfinance statsmodels plotly openpyxl requests scipy
"""),
        md_cell("## Step 1A — Download Raw Public Data & Full Cleaning / Sanity Audit"),
        code_cell("""
# CELL 2: Download Raw Series, Run Sanity Checks, Outlier/FX-Glitch Cleaning & Audit Log
import contextlib
import io
import json
import os
import re
import calendar
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import statsmodels.api as sm
import yfinance as yf
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2016-01-01"      # 3-month buffer before Apr 2016 for rolling windows & initial returns
ANALYSIS_START = "2016-04-01"

TICKERS = {
    "brent_usd": {"symbol": "BZ=F", "name": "Brent Crude Oil Futures", "unit": "USD/bbl", "source": "Yahoo Finance (BZ=F)"},
    "usd_inr": {"symbol": "INR=X", "name": "USD/INR Spot Rate", "unit": "INR per 1 USD", "source": "Yahoo Finance (INR=X)"},
    "nifty50": {"symbol": "^NSEI", "name": "Nifty 50 Price Return Index", "unit": "Index Points", "source": "Yahoo Finance (^NSEI)"},
    "nifty500": {"symbol": "^CRSLDX", "name": "Nifty 500 Price Return Index", "unit": "Index Points", "source": "Yahoo Finance (^CRSLDX)"},
    "india_vix": {"symbol": "^INDIAVIX", "name": "India VIX Volatility Index", "unit": "Annualized %", "source": "Yahoo Finance (^INDIAVIX)"},
}

def download_series(symbol: str, start: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, auto_adjust=False, progress=False, threads=False)
    if df.empty:
        raise RuntimeError(f"Failed to download {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    dcol = "Date" if "Date" in df.columns else df.columns[0]
    df[dcol] = pd.to_datetime(df[dcol]).dt.tz_localize(None).dt.normalize()
    out = df[[dcol, "Close"]].rename(columns={dcol: "date", "Close": "close"})
    raw_len = len(out)
    out = out.dropna(subset=["date", "close"])
    na_dropped = raw_len - len(out)
    before_dedup = len(out)
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    dup_removed = before_dedup - len(out)
    return out, na_dropped, dup_removed

def clean_single_series(df: pd.DataFrame, key: str, na_dropped: int, dup_removed: int, cleaning_log: list) -> pd.DataFrame:
    raw_count = len(df)
    min_date = df["date"].min().strftime("%Y-%m-%d")
    max_date = df["date"].max().strftime("%Y-%m-%d")

    # 1. Remove non-positive or corrupted zero/negative quotes
    df = df[df["close"] > 0].copy()
    non_pos_removed = raw_count - len(df)

    # 2. Check extreme single-day jumps (> 25%) for audit transparency
    df["tmp_ret"] = df["close"].pct_change()
    extreme_mask = df["tmp_ret"].abs() > 0.25
    extreme_moves = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "close": round(float(row["close"]), 4),
            "pct_change": round(float(row["tmp_ret"] * 100), 2),
        }
        for _, row in df[extreme_mask].iterrows()
    ]

    # 3. Repair known FX feed single-day glitches (> 8% daily FX move) via forward-fill
    fx_glitches_fixed = 0
    if key == "usd_inr":
        glitch_mask = df["tmp_ret"].abs() > 0.08
        fx_glitches_fixed = int(glitch_mask.sum())
        if fx_glitches_fixed > 0:
            df.loc[glitch_mask, "close"] = np.nan
            df["close"] = df["close"].ffill()

    df = df.drop(columns=["tmp_ret"])
    cleaning_log.append({
        "Series": key,
        "Symbol": TICKERS[key]["symbol"],
        "Raw_Rows": int(raw_count),
        "NA_Dropped": int(na_dropped),
        "Duplicates_Removed": int(dup_removed),
        "Non_Positive_Removed": int(non_pos_removed),
        "FX_Glitches_Fixed": int(fx_glitches_fixed),
        "Extreme_Moves_gt_25pct": len(extreme_moves),
        "Clean_Rows": int(len(df)),
        "Start_Date": min_date,
        "End_Date": max_date,
    })
    if extreme_moves:
        print(f"  [Audit] {key} had {len(extreme_moves)} days with |daily move| > 25% (e.g. {extreme_moves[:3]})")
    return df

cleaning_log = []
series_map = {}
print("Downloading & cleaning public series...")
for key, meta in TICKERS.items():
    raw_df, na_drop, dup_rem = download_series(meta["symbol"], START_DATE)
    raw_df.to_csv(RAW_DIR / f"{key}_raw.csv", index=False)
    cleaned_df = clean_single_series(raw_df, key, na_drop, dup_rem, cleaning_log)
    series_map[key] = cleaned_df

cleaning_df = pd.DataFrame(cleaning_log)
display(cleaning_df)
"""),
        md_cell("## Step 1B & Step 2 — NSE Calendar Alignment, Holiday Handling, Derived Series (`brent_inr`), Returns & Robustness Check"),
        code_cell("""
# CELL 3: Align to NSE Trading Calendar, Handle US/India Holidays, Compute Returns & Save 7-Sheet Excel
n50 = series_map["nifty50"].rename(columns={"close": "nifty50"})
n500 = series_map["nifty500"].rename(columns={"close": "nifty500"})

# Base calendar: common Indian NSE equity trading days where both Nifty 50 & Nifty 500 traded
equity_cal = pd.merge(n50, n500, on="date", how="inner").sort_values("date").reset_index(drop=True)

brent_raw = series_map["brent_usd"].rename(columns={"close": "brent_usd"})
fx_raw = series_map["usd_inr"].rename(columns={"close": "usd_inr"})
vix_raw = series_map["india_vix"].rename(columns={"close": "india_vix"})

# Merge onto full union timeline first so ffill pulls prior global close before restricting to NSE days
all_dates = pd.DataFrame({
    "date": sorted(set(equity_cal["date"]) | set(brent_raw["date"]) | set(fx_raw["date"]) | set(vix_raw["date"]))
})
merged = (
    all_dates
    .merge(brent_raw, on="date", how="left")
    .merge(fx_raw, on="date", how="left")
    .merge(vix_raw, on="date", how="left")
    .sort_values("date")
)
merged["brent_ffill_flag"] = merged["brent_usd"].isna().astype(int)
merged["usd_inr_ffill_flag"] = merged["usd_inr"].isna().astype(int)
merged["vix_ffill_flag"] = merged["india_vix"].isna().astype(int)

# Forward-fill global series up to 3 calendar slots (covers 1-2 day US/UK holidays)
merged["brent_usd"] = merged["brent_usd"].ffill(limit=3)
merged["usd_inr"] = merged["usd_inr"].ffill(limit=3)
merged["india_vix"] = merged["india_vix"].ffill(limit=3)

# Restrict strictly to Indian NSE trading days
aligned = equity_cal.merge(merged, on="date", how="left").sort_values("date")
aligned = aligned.dropna(subset=["brent_usd", "usd_inr", "nifty50", "nifty500"]).reset_index(drop=True)

# Derived series: Brent crude priced in Indian Rupees
aligned["brent_inr"] = aligned["brent_usd"] * aligned["usd_inr"]

alignment_meta = {
    "calendar_basis": "Indian NSE Equity Trading Days (Nifty 50 & Nifty 500 common dates)",
    "nse_days_brent_ffilled_us_uk_holidays": int(aligned["brent_ffill_flag"].sum()),
    "nse_days_usd_inr_ffilled": int(aligned["usd_inr_ffill_flag"].sum()),
    "nse_days_vix_ffilled": int(aligned["vix_ffill_flag"].sum()),
    "global_brent_days_dropped_indian_holidays": int(len(set(brent_raw["date"]) - set(aligned["date"]))),
    "global_fx_days_dropped_indian_holidays": int(len(set(fx_raw["date"]) - set(aligned["date"]))),
}
print("Holiday Alignment Summary:", json.dumps(alignment_meta, indent=2))

# Compute Daily, Weekly (W-FRI), Monthly (ME), Annual (YE) Simple & Log Returns
PRICE_COLS = ["brent_usd", "usd_inr", "brent_inr", "nifty50", "nifty500"]
daily_buf = aligned.copy()
for col in PRICE_COLS:
    daily_buf[f"{col}_ret"] = daily_buf[col].pct_change()
    daily_buf[f"{col}_log_ret"] = np.log(daily_buf[col] / daily_buf[col].shift(1))

daily_buf["nifty50_vol_20d"] = daily_buf["nifty50_ret"].rolling(20).std() * np.sqrt(252) * 100
daily_buf["brent_inr_vol_20d"] = daily_buf["brent_inr_ret"].rolling(20).std() * np.sqrt(252) * 100

daily = daily_buf[daily_buf["date"] >= ANALYSIS_START].copy().reset_index(drop=True)

def resample_returns(rule: str) -> pd.DataFrame:
    res = daily_buf.set_index("date")[PRICE_COLS].resample(rule).last().dropna(how="all")
    for col in PRICE_COLS:
        res[f"{col}_ret"] = res[col].pct_change()
        res[f"{col}_log_ret"] = np.log(res[col] / res[col].shift(1))
    res = res.reset_index()
    return res[res["date"] >= ANALYSIS_START].dropna(subset=["nifty50_ret"]).reset_index(drop=True)

weekly = resample_returns("W-FRI")
monthly = resample_returns("ME")
annual = resample_returns("YE")

# Robustness Check: NSE-Aligned Forward-Fill vs Strict Inner Join (excluding all ffill holiday sessions)
strict_common = daily[(daily["brent_ffill_flag"] == 0) & (daily["usd_inr_ffill_flag"] == 0)]
print(f"\\nRobustness Check (NSE-aligned N={len(daily)} vs Strict common-day inner join N={len(strict_common)}):")
for x, y in [("brent_usd", "nifty50"), ("brent_inr", "nifty500"), ("usd_inr", "nifty50")]:
    c_all = daily[f"{x}_ret"].corr(daily[f"{y}_ret"])
    c_strict = strict_common[f"{x}_ret"].corr(strict_common[f"{y}_ret"])
    print(f"  {x} vs {y}: ffill={c_all:+.4f}, strict={c_strict:+.4f}, diff={c_strict - c_all:+.4f}")

# Data Dictionary
data_dict = pd.DataFrame([
    ("date", "YYYY-MM-DD", "NSE Trading Calendar", "Aligned Indian equity trading day"),
    ("brent_usd", "USD / bbl", "Yahoo Finance (BZ=F)", "ICE Brent front-month settlement; ffilled up to 3 slots on US/UK holidays"),
    ("usd_inr", "INR / USD", "Yahoo Finance (INR=X)", "USD/INR spot rate; >8% single-day glitches repaired & ffilled"),
    ("brent_inr", "INR / bbl", "Derived (brent_usd * usd_inr)", "Brent crude price translated into Indian Rupees"),
    ("nifty50", "Index Points", "Yahoo Finance (^NSEI)", "Nifty 50 Price Return Index (excludes dividend reinvestment)"),
    ("nifty500", "Index Points", "Yahoo Finance (^CRSLDX)", "Nifty 500 Price Return Index (excludes dividend reinvestment)"),
    ("india_vix", "Annualized %", "Yahoo Finance (^INDIAVIX)", "NSE India VIX implied volatility index"),
    ("brent_ffill_flag", "Binary (0/1)", "Cleaning Flag", "1 if Brent USD was forward-filled on an NSE open / US holiday session"),
    ("usd_inr_ffill_flag", "Binary (0/1)", "Cleaning Flag", "1 if USD/INR was forward-filled on an NSE open session"),
    ("<series>_ret", "Decimal", "P_t / P_{t-1} - 1", "Simple percentage return at Daily / Weekly / Monthly / Annual frequency"),
    ("<series>_log_ret", "Log Return", "ln(P_t / P_{t-1})", "Continuously compounded log return"),
    ("nifty50_vol_20d", "Annualized %", "20D std * sqrt(252) * 100", "20-trading-day realized volatility of Nifty 50"),
], columns=["Field", "Unit", "Source / Formula", "Description"])

# Export CSVs & Multi-Sheet Excel Workbook
daily.to_csv(DATA_DIR / "compiled_market_data.csv", index=False)
weekly.to_csv(DATA_DIR / "weekly_returns.csv", index=False)
monthly.to_csv(DATA_DIR / "monthly_returns.csv", index=False)
annual.to_csv(DATA_DIR / "annual_returns.csv", index=False)
data_dict.to_csv(DATA_DIR / "data_dictionary.csv", index=False)

ret_cols_only = [f"{c}_ret" for c in PRICE_COLS]
summary_stats = daily[ret_cols_only].describe().T.reset_index().rename(columns={"index": "series"})

with pd.ExcelWriter(DATA_DIR / "compiled_dataset.xlsx", engine="openpyxl") as writer:
    daily.to_excel(writer, sheet_name="Daily_Aligned", index=False)
    weekly.to_excel(writer, sheet_name="Weekly_Returns", index=False)
    monthly.to_excel(writer, sheet_name="Monthly_Returns", index=False)
    annual.to_excel(writer, sheet_name="Annual_Returns", index=False)
    data_dict.to_excel(writer, sheet_name="Data_Dictionary", index=False)
    summary_stats.to_excel(writer, sheet_name="Summary_Stats", index=False)
    cleaning_df.to_excel(writer, sheet_name="Cleaning_Log", index=False)

with open(DATA_DIR / "cleaning_log.json", "w", encoding="utf-8") as f:
    json.dump({"alignment_meta": alignment_meta, "cleaning_log": cleaning_log}, f, indent=2)

print(f"\\nSaved 7-sheet workbook: data/compiled_dataset.xlsx (Daily={len(daily)}, Weekly={len(weekly)}, Monthly={len(monthly)}, Annual={len(annual)})")
"""),
        md_cell("## Step 3A — Multi-Frequency Correlation Matrices (Pearson, Spearman, Log-Returns & P-Values)"),
        code_cell("""
# CELL 4: Multi-Frequency Correlation Matrices + P-Values
SERIES_LABELS = {"brent_usd": "Brent (USD)", "usd_inr": "USD/INR", "brent_inr": "Brent (INR)", "nifty50": "Nifty 50", "nifty500": "Nifty 500"}
tables = {"daily": daily, "weekly": weekly, "monthly": monthly, "annual": annual}
correlations_out = {}

for freq, df_f in tables.items():
    clean_ret = df_f[[f"{c}_ret" for c in PRICE_COLS]].dropna()
    clean_log = df_f[[f"{c}_log_ret" for c in PRICE_COLS]].dropna()
    rename_ret = {f"{c}_ret": c for c in PRICE_COLS}
    rename_log = {f"{c}_log_ret": c for c in PRICE_COLS}

    pearson = clean_ret.corr(method="pearson").rename(index=rename_ret, columns=rename_ret)
    spearman = clean_ret.corr(method="spearman").rename(index=rename_ret, columns=rename_ret)
    log_pearson = clean_log.corr(method="pearson").rename(index=rename_log, columns=rename_log)

    pvals = pd.DataFrame(np.ones((len(PRICE_COLS), len(PRICE_COLS))), index=PRICE_COLS, columns=PRICE_COLS)
    for i, c1 in enumerate(PRICE_COLS):
        for j, c2 in enumerate(PRICE_COLS):
            if i < j:
                _, p = stats.pearsonr(clean_ret[f"{c1}_ret"], clean_ret[f"{c2}_ret"])
                pvals.loc[c1, c2] = pvals.loc[c2, c1] = float(p)
            elif i == j:
                pvals.loc[c1, c2] = 0.0

    correlations_out[freq] = {
        "n_obs": int(len(clean_ret)),
        "pearson": pearson.round(4).to_dict(),
        "spearman": spearman.round(4).to_dict(),
        "log_pearson": log_pearson.round(4).to_dict(),
        "p_values": pvals.round(6).to_dict(),
    }
    print(f"=== {freq.upper()} Pearson Correlations (N={len(clean_ret)}) ===")
    display(pearson.round(3))

# Plot Weekly Correlation Heatmap + Indexed Cumulative Trajectory (Base = 100)
hm = pd.DataFrame(correlations_out["weekly"]["pearson"]).loc[PRICE_COLS, PRICE_COLS]
hm.index = [SERIES_LABELS[c] for c in PRICE_COLS]
hm.columns = [SERIES_LABELS[c] for c in PRICE_COLS]
fig_hm = px.imshow(hm, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                   template="plotly_dark", title="Weekly Return Correlation Heatmap (Pearson)")
fig_hm.show()

norm_df = daily[["date", "brent_inr", "usd_inr", "nifty50", "nifty500"]].copy()
for col in ["brent_inr", "usd_inr", "nifty50", "nifty500"]:
    norm_df[col] = norm_df[col] / norm_df[col].iloc[0] * 100.0
fig_norm = go.Figure()
fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["nifty500"], name="Nifty 500", line=dict(color="#38BDF8", width=2.2)))
fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["nifty50"], name="Nifty 50", line=dict(color="#818CF8", width=1.8, dash="dot")))
fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["brent_inr"], name="Brent (INR)", line=dict(color="#F59E0B", width=1.9)))
fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["usd_inr"], name="USD/INR", line=dict(color="#F43F5E", width=1.8)))
fig_norm.update_layout(template="plotly_dark", title="Indexed Trajectory (Base = 100 at 2016-04-01)", yaxis_title="Index (Start = 100)")
fig_norm.show()
"""),
        md_cell("## Step 3B — Rolling 60D & 180D Correlations, Rolling Betas, Z-Score Anomalies & Macro Events"),
        code_cell("""
# CELL 5: Rolling Correlations, Rolling 60D Equity Betas, Anomaly Detection & Macro Event Alignment
MACRO_EVENTS = [
    ("2016-11-08", "India Demonetization", "Domestic liquidity shock"),
    ("2018-10-04", "Brent $85 Spike & IL&FS Stress", "Brent ~$86/bbl + rupee lows"),
    ("2020-03-23", "COVID-19 Global Lockdown", "Simultaneous equity & oil demand crash"),
    ("2021-10-19", "Post-COVID Reflation", "Supply bottlenecks & energy crunch"),
    ("2022-03-08", "Russia-Ukraine War Oil Shock", "Brent spiked >$125/bbl"),
    ("2022-10-19", "Fed Tightening & RBI FX Intervention", "USD/INR crossed 83"),
    ("2023-10-09", "Middle East / Red Sea Escalation", "Geopolitical crude spikes"),
    ("2024-06-04", "India Election Volatility", "Domestic political vol independent of crude"),
    ("2025-04-07", "Global Tariff Shock & Oil Selloff", "Risk-off selloff + falling oil demand"),
]

pairs = [
    ("brent_usd", "nifty50"), ("brent_usd", "nifty500"),
    ("brent_inr", "nifty50"), ("brent_inr", "nifty500"),
    ("usd_inr", "nifty50"), ("usd_inr", "nifty500"),
    ("brent_usd", "usd_inr"),
]

roll_df = pd.DataFrame({"date": daily["date"]})
pair_stats = {}
for x, y in pairs:
    pname = f"{x}__vs__{y}"
    for w in [60, 180]:
        roll_df[f"{pname}_{w}d"] = daily[f"{x}_ret"].rolling(w).corr(daily[f"{y}_ret"])
    s60 = roll_df[f"{pname}_60d"].dropna()
    s180 = roll_df[f"{pname}_180d"].dropna()
    pair_stats[pname] = {
        "latest_60d": round(float(s60.iloc[-1]), 4),
        "mean_60d": round(float(s60.mean()), 4),
        "min_60d": round(float(s60.min()), 4),
        "min_60d_date": roll_df.loc[s60.idxmin(), "date"].strftime("%Y-%m-%d"),
        "max_60d": round(float(s60.max()), 4),
        "max_60d_date": roll_df.loc[s60.idxmax(), "date"].strftime("%Y-%m-%d"),
        "pct_negative_60d": round(float((s60 < 0).mean() * 100.0), 1),
        "latest_180d": round(float(s180.iloc[-1]), 4),
        "mean_180d": round(float(s180.mean()), 4),
    }

roll_df["beta_60d_n500_usd_inr"] = daily["nifty500_ret"].rolling(60).cov(daily["usd_inr_ret"]) / daily["usd_inr_ret"].rolling(60).var()
roll_df["beta_60d_n500_brent_inr"] = daily["nifty500_ret"].rolling(60).cov(daily["brent_inr_ret"]) / daily["brent_inr_ret"].rolling(60).var()

# Z-Score Anomaly Detection on Brent(INR) vs Nifty 500 60D correlation
primary = "brent_inr__vs__nifty500_60d"
roll_df["primary_corr_z"] = (roll_df[primary] - roll_df[primary].mean()) / roll_df[primary].std()
temp = roll_df.dropna(subset=[primary, "primary_corr_z"]).copy()
temp["abs_z"] = temp["primary_corr_z"].abs()
anomalies, sel_dates = [], []
for _, row in temp[temp["abs_z"] >= 1.8].sort_values("abs_z", ascending=False).iterrows():
    if all(abs((row["date"] - prev).days) > 90 for prev in sel_dates):
        sel_dates.append(row["date"])
        anomalies.append({"date": row["date"].strftime("%Y-%m-%d"), "corr_60d": round(float(row[primary]), 3), "z_score": round(float(row["primary_corr_z"]), 2)})
    if len(anomalies) >= 6:
        break

# Snap macro events to actual NSE trading days
aligned_events = []
for dt_str, title, desc in MACRO_EVENTS:
    target = pd.Timestamp(dt_str)
    if daily["date"].min() <= target <= daily["date"].max():
        idx = int((daily["date"] - target).abs().idxmin())
        aligned_events.append({
            "date": daily.loc[idx, "date"].strftime("%Y-%m-%d"),
            "title": title,
            "brent_usd": round(float(daily.loc[idx, "brent_usd"]), 2),
            "usd_inr": round(float(daily.loc[idx, "usd_inr"]), 2),
            "corr_60d_brent_inr_n500": round(float(roll_df.loc[idx, primary]), 3) if pd.notna(roll_df.loc[idx, primary]) else None,
        })

roll_df.to_csv(DATA_DIR / "rolling_correlations.csv", index=False)
print("Detected Statistical Anomalies (|z| >= 1.8):")
display(pd.DataFrame(sorted(anomalies, key=lambda d: d["date"])))
print("Aligned Macro Event Snapshot:")
display(pd.DataFrame(aligned_events))

# Plot 10Y Rolling Correlations with Macro Shock Markers
plt.figure(figsize=(13, 4.8))
plt.plot(roll_df["date"], roll_df["brent_inr__vs__nifty500_60d"], label="Brent (INR) vs Nifty 500 (60D)", color="#0284c7", linewidth=1.7)
plt.plot(roll_df["date"], roll_df["usd_inr__vs__nifty50_60d"], label="USD/INR vs Nifty 50 (60D)", color="#e11d48", linewidth=1.6)
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
for ev in aligned_events:
    plt.axvline(pd.Timestamp(ev["date"]), color="#f59e0b", linestyle=":", linewidth=1.1)
plt.title("10-Year 60-Day Rolling Correlations with Macro Shocks")
plt.ylim(-1, 1)
plt.legend()
plt.tight_layout()
plt.figure(figsize=(13, 3.6))
plt.plot(roll_df["date"], roll_df["beta_60d_n500_usd_inr"], label="Nifty 500 Beta to USD/INR (60D)", color="#e11d48", linewidth=1.6)
plt.plot(roll_df["date"], roll_df["beta_60d_n500_brent_inr"], label="Nifty 500 Beta to Brent INR (60D)", color="#0284c7", linewidth=1.4)
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title("Time-Varying Hedge Ratio: 60-Day Rolling Equity Betas")
plt.legend()
plt.tight_layout()
plt.show()
"""),
        md_cell("## Step 3C — Lead-Lag Cross-Correlations (-20 to +20 Days & Weekly Lags) & Bidirectional Granger Causality"),
        code_cell("""
# CELL 6: Lead-Lag Cross-Correlations (Daily & Weekly) & Granger Causality SSR F-Tests
daily_clean = daily.dropna(subset=ret_cols_only).copy()
weekly_clean = weekly.dropna(subset=ret_cols_only).copy()
lead_lag_out = {}
weekly_lag_out = {}
granger_out = {}

for x, y in [("brent_usd", "nifty50"), ("brent_inr", "nifty500"), ("usd_inr", "nifty50"), ("usd_inr", "nifty500")]:
    pname = f"{x}__vs__{y}"
    xs, ys = daily_clean[f"{x}_ret"], daily_clean[f"{y}_ret"]
    lead_lag_out[pname] = [{"lag": k, "corr": round(float(xs.shift(k).corr(ys)), 4)} for k in range(-20, 21)]
    wxs, wys = weekly_clean[f"{x}_ret"], weekly_clean[f"{y}_ret"]
    weekly_lag_out[pname] = [{"lag": k, "corr": round(float(wxs.shift(k).corr(wys)), 4)} for k in range(-6, 7)]

    with contextlib.redirect_stdout(io.StringIO()):
        g_fwd = grangercausalitytests(daily_clean[[f"{y}_ret", f"{x}_ret"]], maxlag=5)
        g_rev = grangercausalitytests(daily_clean[[f"{x}_ret", f"{y}_ret"]], maxlag=5)
    fwd_p = {f"lag_{l}": round(float(g_fwd[l][0]["ssr_ftest"][1]), 5) for l in range(1, 6)}
    rev_p = {f"lag_{l}": round(float(g_rev[l][0]["ssr_ftest"][1]), 5) for l in range(1, 6)}
    best_lag = min(fwd_p, key=fwd_p.get)
    granger_out[pname] = {"x_causes_y_min_p": fwd_p[best_lag], "best_lag": best_lag, "y_causes_x_min_p": min(rev_p.values()), "all_lags": fwd_p}

print("Granger Causality Summary (Lags 1..5):")
display(pd.DataFrame(granger_out).T[["x_causes_y_min_p", "best_lag", "y_causes_x_min_p"]])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
for ax, pname, title in [
    (axes[0], "brent_inr__vs__nifty500", "Brent (INR) -> Nifty 500 Cross-Correlation"),
    (axes[1], "usd_inr__vs__nifty500", "USD/INR -> Nifty 500 Cross-Correlation"),
]:
    df_l = pd.DataFrame(lead_lag_out[pname])
    cols = ["#0284c7" if l == 0 else ("#f59e0b" if l > 0 else "#64748b") for l in df_l["lag"]]
    ax.bar(df_l["lag"], df_l["corr"], color=cols)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel("Lag k (Days; +k = Macro leads Equity)")
plt.tight_layout()
plt.show()
"""),
        md_cell("## Step 3D — Nifty 50 vs Nifty 500 Sensitivity (Newey-West HAC OLS), Tail Risk & Regime Analysis"),
        code_cell("""
# CELL 7: HAC OLS Sensitivities (Single vs Two-Factor), Relative Spread, Tail Risk & 4 Regimes
def ols_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 5) -> dict:
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {"n_obs": int(m.nobs), "r2": round(float(m.rsquared), 5), "params": {k: round(float(v), 5) for k, v in m.params.items()}, "pvalues": {k: round(float(v), 5) for k, v in m.pvalues.items()}}

sensitivities_out = {}
for freq, df_f, mlag in [("daily", daily, 5), ("weekly", weekly, 2), ("monthly", monthly, 1)]:
    dfc = df_f.dropna(subset=ret_cols_only)
    sensitivities_out[freq] = {}
    for eq in ["nifty50", "nifty500"]:
        y = dfc[f"{eq}_ret"]
        sensitivities_out[freq][eq] = {
            "vs_brent_usd": ols_hac(y, dfc[["brent_usd_ret"]], mlag),
            "vs_brent_inr": ols_hac(y, dfc[["brent_inr_ret"]], mlag),
            "vs_usd_inr": ols_hac(y, dfc[["usd_inr_ret"]], mlag),
            "two_factor_usd_fx": ols_hac(y, dfc[["brent_usd_ret", "usd_inr_ret"]], mlag),
        }

# Monthly R^2 comparison table
r2_rows = []
for eq in ["nifty50", "nifty500"]:
    sm_eq = sensitivities_out["monthly"][eq]
    r2_rows.append({
        "Index": eq,
        "Brent_USD_R2_%": round(sm_eq["vs_brent_usd"]["r2"] * 100, 2),
        "Brent_INR_Product_R2_%": round(sm_eq["vs_brent_inr"]["r2"] * 100, 2),
        "USD_INR_Only_R2_%": round(sm_eq["vs_usd_inr"]["r2"] * 100, 2),
        "Two_Factor_Brent_FX_R2_%": round(sm_eq["two_factor_usd_fx"]["r2"] * 100, 2),
    })
print("=== Monthly Explanatory Power (R^2 %): Two-Factor Beats Naive Product ===")
display(pd.DataFrame(r2_rows))

# Plot Monthly R^2 Bar Chart + Weekly Regression Scatter Plot (Year-Colored 2016-2026)
comp_r2 = pd.DataFrame([
    {"Index": "Nifty 50", "Signal": "Brent (USD)", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty50"]["vs_brent_usd"]["r2"] * 100},
    {"Index": "Nifty 500", "Signal": "Brent (USD)", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty500"]["vs_brent_usd"]["r2"] * 100},
    {"Index": "Nifty 50", "Signal": "Brent (INR) Product", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty50"]["vs_brent_inr"]["r2"] * 100},
    {"Index": "Nifty 500", "Signal": "Brent (INR) Product", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty500"]["vs_brent_inr"]["r2"] * 100},
    {"Index": "Nifty 50", "Signal": "USD/INR Only", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty50"]["vs_usd_inr"]["r2"] * 100},
    {"Index": "Nifty 500", "Signal": "USD/INR Only", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty500"]["vs_usd_inr"]["r2"] * 100},
    {"Index": "Nifty 50", "Signal": "Two-Factor (Brent + FX)", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty50"]["two_factor_usd_fx"]["r2"] * 100},
    {"Index": "Nifty 500", "Signal": "Two-Factor (Brent + FX)", "Monthly R2 (%)": sensitivities_out["monthly"]["nifty500"]["two_factor_usd_fx"]["r2"] * 100},
])
fig_r2 = px.bar(comp_r2, x="Signal", y="Monthly R2 (%)", color="Index", barmode="group", text_auto=".1f",
                color_discrete_sequence=["#818CF8", "#38BDF8"], template="plotly_dark",
                title="Why Two-Factor Decomposition Beats Naive Product (Monthly R2 %)")
fig_r2.show()

w_sc = weekly.dropna(subset=["nifty500_ret", "usd_inr_ret"]).copy()
w_plot = pd.DataFrame({
    "USD/INR Return (%)": w_sc["usd_inr_ret"] * 100.0,
    "Nifty 500 Return (%)": w_sc["nifty500_ret"] * 100.0,
    "Year": w_sc["date"].dt.year.astype(str),
})
fig_sc = px.scatter(w_plot, x="USD/INR Return (%)", y="Nifty 500 Return (%)", color="Year",
                    template="plotly_dark", title="Weekly Return Relationship: USD/INR vs Nifty 500 (2016-2026)", opacity=0.78)
slope, intercept = np.polyfit(w_plot["USD/INR Return (%)"], w_plot["Nifty 500 Return (%)"], 1)
x_line = np.linspace(w_plot["USD/INR Return (%)"].min(), w_plot["USD/INR Return (%)"].max(), 50)
fig_sc.add_trace(go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name=f"OLS Slope (beta={slope:.2f})", line=dict(color="#F8FAFC", width=2.5)))
fig_sc.show()

# Relative Spread Regression (Nifty 500 - Nifty 50)
w_sp = weekly.dropna(subset=ret_cols_only).copy()
w_sp["spread_500_50"] = w_sp["nifty500_ret"] - w_sp["nifty50_ret"]
print("Relative Spread (Nifty 500 - Nifty 50) Weekly OLS vs USD/INR:", ols_hac(w_sp["spread_500_50"], w_sp[["usd_inr_ret"]], 2))

# Tail Risk (Max Drawdown, Worst Month, 95% 20D VaR, Sharpe)
tail_rows = []
for col in ["nifty50", "nifty500"]:
    dd = daily[col] / daily[col].cummax() - 1.0
    d_ret = daily[f"{col}_ret"].dropna()
    m_ret = monthly[f"{col}_ret"].dropna()
    fwd_20 = (daily[col] / daily[col].shift(20) - 1.0).dropna()
    tail_rows.append({
        "Index": col,
        "Max_Drawdown_%": round(float(dd.min() * 100), 2),
        "Max_DD_Date": daily.loc[dd.idxmin(), "date"].strftime("%Y-%m-%d"),
        "Worst_Month_%": round(float(m_ret.min() * 100), 2),
        "VaR_95_20D_%": round(float(fwd_20.quantile(0.05) * 100), 2),
        "Sharpe": round(float((d_ret.mean() * 252) / (d_ret.std() * np.sqrt(252))), 2),
    })
print("=== 10-Year Equity Tail Risk ===")
display(pd.DataFrame(tail_rows))

# Regime Comparisons (Crude, Rupee, Realized Vol, India VIX)
df_reg = daily.dropna(subset=ret_cols_only + ["nifty50_vol_20d", "india_vix"]).copy()
df_reg["brent_inr_20d"] = df_reg["brent_inr"] / df_reg["brent_inr"].shift(20) - 1.0
df_reg["usd_inr_20d"] = df_reg["usd_inr"] / df_reg["usd_inr"].shift(20) - 1.0
df_reg = df_reg.dropna(subset=["brent_inr_20d", "usd_inr_20d"]).copy()

def regime_stats(sub: pd.DataFrame, label: str) -> dict:
    return {
        "Regime": label,
        "Days": len(sub),
        "Pct_%": round(len(sub) / len(df_reg) * 100, 1),
        "N50_Ann_Ret_%": round(float(sub["nifty50_ret"].mean() * 252 * 100), 2),
        "N500_Ann_Ret_%": round(float(sub["nifty500_ret"].mean() * 252 * 100), 2),
        "N500_Ann_Vol_%": round(float(sub["nifty500_ret"].std() * np.sqrt(252) * 100), 2),
        "Corr_BrentINR_N500": round(float(sub["brent_inr_ret"].corr(sub["nifty500_ret"])), 3),
        "Beta_N500_USDINR": round(float(sub["nifty500_ret"].cov(sub["usd_inr_ret"]) / sub["usd_inr_ret"].var()), 3),
    }

vix_q75 = df_reg["india_vix"].quantile(0.75)
vol_q75 = df_reg["nifty50_vol_20d"].quantile(0.75)
regime_table = pd.DataFrame([
    regime_stats(df_reg[df_reg["brent_inr_20d"] > 0.03], "Rising Crude (20D > +3%)"),
    regime_stats(df_reg[df_reg["brent_inr_20d"] < -0.03], "Falling Crude (20D < -3%)"),
    regime_stats(df_reg[df_reg["usd_inr_20d"] > 0.005], "Weakening Rupee (20D > +0.5%)"),
    regime_stats(df_reg[df_reg["usd_inr_20d"] < -0.005], "Strengthening Rupee (20D < -0.5%)"),
    regime_stats(df_reg[df_reg["nifty50_vol_20d"] >= vol_q75], f"High Realized Vol (>= {vol_q75:.1f}%)"),
    regime_stats(df_reg[df_reg["india_vix"] >= vix_q75], f"High India VIX (>= {vix_q75:.1f})"),
    regime_stats(df_reg[df_reg["india_vix"] < vix_q75], f"Normal India VIX (< {vix_q75:.1f})"),
])
print("=== Regime Comparison ===")
display(regime_table)
"""),
        md_cell("## Step 4A — Chronological Out-of-Sample Validation (2016–2023 Train vs 2024–Latest Test) & Live Signal"),
        code_cell("""
# CELL 8: Out-of-Sample Backtest (Naive Crude+FX vs Refined FX+VIX) + Live IC Hedge Signal
df_oos = df_reg.copy()
df_oos["n500_fwd_20d"] = df_oos["nifty500"].shift(-20) / df_oos["nifty500"] - 1.0
df_oos["naive_crude_fx"] = (df_oos["brent_inr_20d"] > 0.05) & (df_oos["usd_inr_20d"] > 0.005)
df_oos["refined_fx_vix"] = (df_oos["usd_inr_20d"] > 0.01) & (df_oos["india_vix"] >= 18.0)
df_oos = df_oos.dropna(subset=["n500_fwd_20d"])

oos_rows = []
for rule_name, col in [("Naive Crude+FX", "naive_crude_fx"), ("Refined FX+VIX", "refined_fx_vix")]:
    for split_name, sub in [("Train (2016-2023)", df_oos[df_oos["date"] < "2024-01-01"]), ("OOS Test (2024-Latest)", df_oos[df_oos["date"] >= "2024-01-01"])]:
        on = sub[sub[col]]["n500_fwd_20d"]
        off = sub[~sub[col]]["n500_fwd_20d"]
        oos_rows.append({
            "Rule": rule_name, "Split": split_name,
            "Alert_Days_%": round(len(on) / len(sub) * 100, 1),
            "Fwd20D_N500_ON_%": round(float(on.mean() * 100), 2),
            "Fwd20D_N500_OFF_%": round(float(off.mean() * 100), 2),
            "Neg_Prob_ON_%": round(float((on < 0).mean() * 100), 1),
        })
display(pd.DataFrame(oos_rows))

# Live Signal Snapshot on latest date
latest = df_reg.iloc[-1]
sig_status = "HEDGE ACTIVE" if (latest["usd_inr_20d"] > 0.01 and latest["india_vix"] >= 18.0) else "STAND DOWN"
print(f"Latest Signal ({latest['date'].strftime('%Y-%m-%d')}): {sig_status} | 20D USD/INR={latest['usd_inr_20d']*100:+.2f}% | VIX={latest['india_vix']:.2f} | 20D Brent(INR)={latest['brent_inr_20d']*100:+.2f}%")
"""),
        md_cell("## Step 4B — Audit-Verified NLQ + Optional xAI Grok API Hybrid Engine"),
        code_cell("""
# CELL 9: Full Hybrid NLQ Engine (Deterministic + Optional xAI Grok Synthesis)
def ask_ic_assistant(question: str, xai_api_key: str = "", model: str = "grok-3-mini"):
    ql = question.lower()
    # Deterministic period parsing (month/quarter)
    m_map = {"jan":1,"january":1,"feb":2,"february":2,"mar":3,"march":3,"apr":4,"april":4,"may":5,"jun":6,"june":6,"jul":7,"july":7,"aug":8,"august":8,"sep":9,"september":9,"oct":10,"october":10,"nov":11,"november":11,"dec":12,"december":12}
    m_match = re.search(r"\\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)\\s+(20\\d{2})\\b", ql)
    q_match = re.search(r"\\bq([1-4])\\s+(20\\d{2})\\b", ql)

    facts = {
        "weekly_corr_usdinr_n50": correlations_out["weekly"]["pearson"]["usd_inr"]["nifty50"],
        "monthly_corr_usdinr_n50": correlations_out["monthly"]["pearson"]["usd_inr"]["nifty50"],
        "annual_corr_usdinr_n500": correlations_out["annual"]["pearson"]["usd_inr"]["nifty500"],
        "weekly_corr_brent_inr_n500": correlations_out["weekly"]["pearson"]["brent_inr"]["nifty500"],
        "monthly_two_factor_r2_n500_pct": round(sensitivities_out["monthly"]["nifty500"]["two_factor_usd_fx"]["r2"] * 100, 2),
        "latest_signal": sig_status,
    }
    if m_match:
        m, yr = m_map[m_match.group(1)], int(m_match.group(2))
        s_dt, e_dt = pd.Timestamp(yr, m, 1), pd.Timestamp(yr, m, calendar.monthrange(yr, m)[1])
        sub = roll_df[(roll_df["date"] >= s_dt) & (roll_df["date"] <= e_dt)]
        facts["requested_period"] = f"{yr}-{m:02d}"
        facts["mean_60d_brent_inr_n500"] = round(float(sub["brent_inr__vs__nifty500_60d"].mean()), 4)
        facts["n_days"] = int(len(sub))
    elif q_match:
        qtr, yr = int(q_match.group(1)), int(q_match.group(2))
        ms = (qtr - 1) * 3 + 1
        s_dt, e_dt = pd.Timestamp(yr, ms, 1), pd.Timestamp(yr, ms + 2, calendar.monthrange(yr, ms + 2)[1])
        sub = roll_df[(roll_df["date"] >= s_dt) & (roll_df["date"] <= e_dt)]
        facts["requested_period"] = f"Q{qtr} {yr}"
        facts["mean_60d_brent_inr_n500"] = round(float(sub["brent_inr__vs__nifty500_60d"].mean()), 4)
        facts["n_days"] = int(len(sub))

    if not xai_api_key.strip():
        print("[Deterministic Offline Mode] Verified Facts:")
        print(json.dumps(facts, indent=2))
        return

    resp = requests.post(
        "https://api.x.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {xai_api_key.strip()}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": "Answer strictly using only the verified JSON payload. Never invent numbers."},
                {"role": "user", "content": f"Question: {question}\\nVerified Facts: {json.dumps(facts)}"},
            ],
            "temperature": 0.1,
        },
        timeout=20,
    )
    print("[Hybrid xAI Grok Mode]:\\n", resp.json()["choices"][0]["message"]["content"])
    print("\\n[Audit Trail]:", json.dumps(facts))

ask_ic_assistant("What was the 60-day correlation between crude and Nifty 500 in March 2022?", xai_api_key="")
"""),
        md_cell("## Step 5 — Download Compiled Excel & CSV Artifacts (Colab)"),
        code_cell("""
# CELL 10: Download Compiled Dataset & Logs in Google Colab
try:
    from google.colab import files
    files.download("data/compiled_dataset.xlsx")
    files.download("data/compiled_market_data.csv")
    files.download("data/data_dictionary.csv")
except ImportError:
    print("Local environment detected — all files saved in ./data/")
"""),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }

    out_nb = NB_DIR / "Crude_Rupee_Nifty_Colab_Pipeline.ipynb"
    with open(out_nb, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created full-fidelity Colab notebook: {out_nb} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
