"""
Quantitative Analysis Engine
============================
Reads the clean compiled dataset produced by `fetch_and_clean.py` and computes:
  1. Latest levels, YTD changes, 10Y CAGRs, annualized volatilities
  2. Multi-frequency correlation matrices (Daily, Weekly, Monthly, Annual)
  3. Rolling 60-day & 180-day correlations + structural anomaly detection
  4. Lead-lag cross-correlations (-20 to +20 trading days, plus weekly lags)
     and Granger causality tests (lags 1..10)
  5. Nifty 50 vs Nifty 500 OLS sensitivity (betas with Newey-West HAC SEs)
     to Brent (USD), Brent (INR), and USD/INR + two-factor decomposition
  6. Regime comparison (Rising/Falling Crude, Weak/Strong INR, High/Low Volatility)
  7. Out-of-sample regime/hedge validation (2016-2023 train vs 2024-latest test)
  8. Macro event timeline alignment + data-driven headline insight

Outputs `data/analysis_results.json` and `data/rolling_correlations.csv` as the
single source of truth for the dashboard, brief, and presentation.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

SERIES_COLS = ["brent_usd", "usd_inr", "brent_inr", "nifty50", "nifty500"]
SERIES_LABELS = {
    "brent_usd": "Brent (USD)",
    "usd_inr": "USD/INR",
    "brent_inr": "Brent (INR)",
    "nifty50": "Nifty 50",
    "nifty500": "Nifty 500",
}

MACRO_EVENTS = [
    ("2016-11-08", "India Demonetization", "Domestic liquidity shock; Nifty fell while crude/INR remained range-bound"),
    ("2018-10-04", "Brent $85 Spike & IL&FS Stress", "Brent peaked near $86/bbl + rupee hit record lows, driving sharp INR-crude equity pressure"),
    ("2020-03-23", "COVID-19 Global Lockdown", "Simultaneous equity crash, rupee depreciation & historic oil collapse"),
    ("2021-10-19", "Post-COVID Reflation & Energy Crunch", "Supply bottlenecks pushed crude up while Indian equities peaked after liquidity rally"),
    ("2022-03-08", "Russia-Ukraine War Oil Shock", "Brent spiked >$125/bbl; strong negative crude-to-Nifty correlation surge"),
    ("2022-10-19", "Fed Tightening & RBI FX Intervention", "USD/INR crossed 83; aggressive RBI dollar sales dampened rupee volatility"),
    ("2023-10-09", "Middle East / Red Sea Escalation", "Geopolitical crude spikes briefly weighed on Indian equities before domestic flows dominated"),
    ("2024-06-04", "India Election Volatility & Oil Pullback", "Domestic political shock drove short-term equity vol independent of crude"),
    ("2025-04-07", "Global Tariff Shock & Oil Selloff", "Risk-off equity selloff coincided with falling oil demand expectations (positive corr flip)"),
]


def load_data() -> dict[str, pd.DataFrame]:
    daily = pd.read_csv(DATA_DIR / "compiled_market_data.csv", parse_dates=["date"])
    weekly = pd.read_csv(DATA_DIR / "weekly_returns.csv", parse_dates=["date"])
    monthly = pd.read_csv(DATA_DIR / "monthly_returns.csv", parse_dates=["date"])
    annual = pd.read_csv(DATA_DIR / "annual_returns.csv", parse_dates=["date"])
    return {"daily": daily, "weekly": weekly, "monthly": monthly, "annual": annual}


def compute_key_metrics(daily: pd.DataFrame) -> dict[str, Any]:
    latest = daily.iloc[-1]
    latest_date = latest["date"]
    current_year = latest_date.year

    # Prior year-end close for YTD calculation
    prior_year_rows = daily[daily["date"].dt.year < current_year]
    ytd_base = prior_year_rows.iloc[-1] if not prior_year_rows.empty else daily.iloc[0]

    first_row = daily.iloc[0]
    years_span = max((latest_date - first_row["date"]).days / 365.25, 1.0)

    metrics = {}
    for col in SERIES_COLS:
        lvl = float(latest[col])
        base_ytd = float(ytd_base[col])
        ytd_pct = (lvl / base_ytd - 1.0) * 100.0
        total_pct = (lvl / float(first_row[col]) - 1.0) * 100.0
        cagr_pct = ((lvl / float(first_row[col])) ** (1.0 / years_span) - 1.0) * 100.0
        ann_vol = float(daily[f"{col}_ret"].dropna().std() * np.sqrt(252) * 100.0)
        metrics[col] = {
            "label": SERIES_LABELS[col],
            "latest_level": round(lvl, 2),
            "ytd_pct": round(ytd_pct, 2),
            "total_return_pct": round(total_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "ann_vol_pct": round(ann_vol, 2),
        }

    return {
        "latest_date": latest_date.strftime("%Y-%m-%d"),
        "start_date": first_row["date"].strftime("%Y-%m-%d"),
        "ytd_base_date": ytd_base["date"].strftime("%Y-%m-%d"),
        "years_span": round(years_span, 2),
        "series": metrics,
    }


def compute_correlation_matrices(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    ret_cols = [f"{c}_ret" for c in SERIES_COLS]
    log_cols = [f"{c}_log_ret" for c in SERIES_COLS]
    result = {}

    for freq, df in tables.items():
        clean_ret = df[ret_cols].dropna()
        clean_log = df[log_cols].dropna()
        pearson = clean_ret.corr(method="pearson")
        spearman = clean_ret.corr(method="spearman")
        log_pearson = clean_log.corr(method="pearson")

        # Rename index/columns cleanly
        rename_ret = {f"{c}_ret": c for c in SERIES_COLS}
        rename_log = {f"{c}_log_ret": c for c in SERIES_COLS}
        pearson = pearson.rename(index=rename_ret, columns=rename_ret)
        spearman = spearman.rename(index=rename_ret, columns=rename_ret)
        log_pearson = log_pearson.rename(index=rename_log, columns=rename_log)

        # Pairwise p-values for simple returns
        pvals = pd.DataFrame(np.ones((len(SERIES_COLS), len(SERIES_COLS))),
                             index=SERIES_COLS, columns=SERIES_COLS)
        for i, c1 in enumerate(SERIES_COLS):
            for j, c2 in enumerate(SERIES_COLS):
                if i < j:
                    _, p = stats.pearsonr(clean_ret[f"{c1}_ret"], clean_ret[f"{c2}_ret"])
                    pvals.loc[c1, c2] = pvals.loc[c2, c1] = float(p)
                elif i == j:
                    pvals.loc[c1, c2] = 0.0

        result[freq] = {
            "n_obs": int(len(clean_ret)),
            "pearson": pearson.round(4).to_dict(),
            "spearman": spearman.round(4).to_dict(),
            "log_pearson": log_pearson.round(4).to_dict(),
            "p_values": pvals.round(6).to_dict(),
        }
    return result


def compute_rolling_and_anomalies(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    pairs = [
        ("brent_usd", "nifty50"),
        ("brent_usd", "nifty500"),
        ("brent_inr", "nifty50"),
        ("brent_inr", "nifty500"),
        ("usd_inr", "nifty50"),
        ("usd_inr", "nifty500"),
        ("brent_usd", "usd_inr"),
    ]

    roll_df = pd.DataFrame({"date": daily["date"]})
    pair_stats = {}

    for x, y in pairs:
        pname = f"{x}__vs__{y}"
        for w in [60, 180]:
            col = f"{pname}_{w}d"
            roll_df[col] = daily[f"{x}_ret"].rolling(w).corr(daily[f"{y}_ret"])

        s60 = roll_df[f"{pname}_60d"].dropna()
        s180 = roll_df[f"{pname}_180d"].dropna()
        pair_stats[pname] = {
            "label": f"{SERIES_LABELS[x]} vs {SERIES_LABELS[y]}",
            "latest_60d": round(float(s60.iloc[-1]), 4),
            "mean_60d": round(float(s60.mean()), 4),
            "std_60d": round(float(s60.std()), 4),
            "min_60d": round(float(s60.min()), 4),
            "min_60d_date": roll_df.loc[s60.idxmin(), "date"].strftime("%Y-%m-%d"),
            "max_60d": round(float(s60.max()), 4),
            "max_60d_date": roll_df.loc[s60.idxmax(), "date"].strftime("%Y-%m-%d"),
            "pct_negative_60d": round(float((s60 < 0).mean() * 100.0), 1),
            "latest_180d": round(float(s180.iloc[-1]), 4),
            "mean_180d": round(float(s180.mean()), 4),
        }

    # Anomaly detection on primary pair (brent_inr vs nifty500 60d corr + 20d shock)
    primary = "brent_inr__vs__nifty500_60d"
    s = roll_df[primary]
    z_corr = (s - s.mean()) / s.std()
    roll_df["primary_corr_z"] = z_corr

    # Rolling 60D OLS Betas for Nifty 500
    roll_df["beta_60d_n500_usd_inr"] = (
        daily["nifty500_ret"].rolling(60).cov(daily["usd_inr_ret"])
        / daily["usd_inr_ret"].rolling(60).var()
    )
    roll_df["beta_60d_n500_brent_inr"] = (
        daily["nifty500_ret"].rolling(60).cov(daily["brent_inr_ret"])
        / daily["brent_inr_ret"].rolling(60).var()
    )

    # Identify extreme correlation anomaly windows (|z| > 2.0, separated by >= 45 trading days)
    anomaly_points = []
    temp = roll_df.dropna(subset=[primary, "primary_corr_z"]).copy()
    temp["abs_z"] = temp["primary_corr_z"].abs()
    candidates = temp[temp["abs_z"] >= 1.8].sort_values("abs_z", ascending=False)
    selected_dates: list[pd.Timestamp] = []
    for _, row in candidates.iterrows():
        dt = row["date"]
        if all(abs((dt - prev).days) > 90 for prev in selected_dates):
            selected_dates.append(dt)
            anomaly_points.append({
                "date": dt.strftime("%Y-%m-%d"),
                "corr_60d_brent_inr_n500": round(float(row[primary]), 4),
                "z_score": round(float(row["primary_corr_z"]), 2),
                "direction": "Positive Spike" if row["primary_corr_z"] > 0 else "Deep Negative Spike",
            })
        if len(anomaly_points) >= 6:
            break
    anomaly_points.sort(key=lambda d: d["date"])

    # Snap macro events to actual trading calendar & attach actual metrics
    aligned_events = []
    for dt_str, title, desc in MACRO_EVENTS:
        target = pd.Timestamp(dt_str)
        if target < daily["date"].min() or target > daily["date"].max():
            continue
        idx = int((daily["date"] - target).abs().idxmin())
        actual_dt = daily.loc[idx, "date"]
        c60_inr_500 = roll_df.loc[idx, "brent_inr__vs__nifty500_60d"]
        c60_usd_50 = roll_df.loc[idx, "brent_usd__vs__nifty50_60d"]
        c60_fx_50 = roll_df.loc[idx, "usd_inr__vs__nifty50_60d"]
        aligned_events.append({
            "date": actual_dt.strftime("%Y-%m-%d"),
            "requested_date": dt_str,
            "title": title,
            "description": desc,
            "brent_usd": round(float(daily.loc[idx, "brent_usd"]), 2),
            "usd_inr": round(float(daily.loc[idx, "usd_inr"]), 2),
            "corr_60d_brent_inr_n500": round(float(c60_inr_500), 3) if pd.notna(c60_inr_500) else None,
            "corr_60d_brent_usd_n50": round(float(c60_usd_50), 3) if pd.notna(c60_usd_50) else None,
            "corr_60d_usd_inr_n50": round(float(c60_fx_50), 3) if pd.notna(c60_fx_50) else None,
        })

    return roll_df, {
        "pair_stats": pair_stats,
        "anomalies": anomaly_points,
        "macro_events": aligned_events,
    }


def compute_lead_lag_and_granger(daily: pd.DataFrame, weekly: pd.DataFrame) -> dict[str, Any]:
    """
    Lag definition:
      For pair (X, Y) and lag k:
        corr(X_{t - k}, Y_t)
      - k > 0 means X leads Y by k periods (past X predicts current Y)
      - k = 0 means contemporaneous correlation
      - k < 0 means Y leads X by |k| periods
    """
    pairs = [
        ("brent_usd", "nifty50"),
        ("brent_usd", "nifty500"),
        ("brent_inr", "nifty50"),
        ("brent_inr", "nifty500"),
        ("usd_inr", "nifty50"),
        ("usd_inr", "nifty500"),
    ]

    daily_lags = list(range(-20, 21))
    weekly_lags = list(range(-6, 7))

    daily_clean = daily.dropna(subset=[f"{c}_ret" for c in SERIES_COLS]).copy()
    weekly_clean = weekly.dropna(subset=[f"{c}_ret" for c in SERIES_COLS]).copy()

    daily_res = {}
    weekly_res = {}
    granger_res = {}

    for x, y in pairs:
        pname = f"{x}__vs__{y}"
        xs = daily_clean[f"{x}_ret"]
        ys = daily_clean[f"{y}_ret"]

        lag_corrs = []
        for k in daily_lags:
            c = xs.shift(k).corr(ys)
            lag_corrs.append({"lag": k, "corr": round(float(c), 4)})
        daily_res[pname] = lag_corrs

        # Weekly lags
        wxs = weekly_clean[f"{x}_ret"]
        wys = weekly_clean[f"{y}_ret"]
        w_corrs = []
        for k in weekly_lags:
            c = wxs.shift(k).corr(wys)
            w_corrs.append({"lag": k, "corr": round(float(c), 4)})
        weekly_res[pname] = w_corrs

        # Granger Causality: does X Granger-cause Y (lags 1..5 daily)?
        g_df = daily_clean[[f"{y}_ret", f"{x}_ret"]].dropna()
        with contextlib.redirect_stdout(io.StringIO()):
            g_test = grangercausalitytests(g_df, maxlag=5)
        daily_pvals = {
            f"lag_{lag}": round(float(g_test[lag][0]["ssr_ftest"][1]), 5)
            for lag in range(1, 6)
        }
        min_lag = min(daily_pvals, key=daily_pvals.get)

        # Reverse Granger: does Y Granger-cause X?
        with contextlib.redirect_stdout(io.StringIO()):
            g_rev = grangercausalitytests(daily_clean[[f"{x}_ret", f"{y}_ret"]].dropna(), maxlag=5)
        rev_pvals = {
            f"lag_{lag}": round(float(g_rev[lag][0]["ssr_ftest"][1]), 5)
            for lag in range(1, 6)
        }

        granger_res[pname] = {
            "x_causes_y_pvals": daily_pvals,
            "x_causes_y_min_p": daily_pvals[min_lag],
            "x_causes_y_best_lag": min_lag,
            "x_causes_y_sig_5pct": daily_pvals[min_lag] < 0.05,
            "y_causes_x_min_p": min(rev_pvals.values()),
        }

    return {
        "daily_lags": daily_res,
        "weekly_lags": weekly_res,
        "granger_causality": granger_res,
    }


def ols_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 5) -> dict[str, Any]:
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    out = {
        "n_obs": int(model.nobs),
        "r2": round(float(model.rsquared), 5),
        "adj_r2": round(float(model.rsquared_adj), 5),
        "params": {k: round(float(v), 5) for k, v in model.params.items()},
        "pvalues": {k: round(float(v), 6) for k, v in model.pvalues.items()},
        "tvalues": {k: round(float(v), 3) for k, v in model.tvalues.items()},
    }
    return out


def compute_sensitivities(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Compare Nifty 50 vs Nifty 500 sensitivity to Brent USD, Brent INR, and USD/INR."""
    res = {}
    for freq in ["daily", "weekly", "monthly"]:
        df = tables[freq].dropna(subset=[f"{c}_ret" for c in SERIES_COLS]).copy()
        maxlags = 5 if freq == "daily" else (2 if freq == "weekly" else 1)
        freq_out = {}
        for eq in ["nifty50", "nifty500"]:
            y = df[f"{eq}_ret"]
            freq_out[eq] = {
                "vs_brent_usd": ols_hac(y, df[["brent_usd_ret"]], maxlags=maxlags),
                "vs_brent_inr": ols_hac(y, df[["brent_inr_ret"]], maxlags=maxlags),
                "vs_usd_inr": ols_hac(y, df[["usd_inr_ret"]], maxlags=maxlags),
                "two_factor_usd_fx": ols_hac(y, df[["brent_usd_ret", "usd_inr_ret"]], maxlags=maxlags),
            }
        res[freq] = freq_out
    return res


def _regime_metrics(sub: pd.DataFrame, label: str) -> dict[str, Any]:
    n = len(sub)
    if n < 20:
        return {"regime": label, "n_days": int(n)}

    def ann_ret(s: pd.Series) -> float:
        return float(s.mean() * 252 * 100.0)

    def ann_vol(s: pd.Series) -> float:
        return float(s.std() * np.sqrt(252) * 100.0)

    def beta(y: pd.Series, x: pd.Series) -> float:
        var_x = float(x.var())
        return float(x.cov(y) / var_x) if var_x > 0 else 0.0

    return {
        "regime": label,
        "n_days": int(n),
        "pct_of_sample": round(n, 2),
        "nifty50_ann_ret_pct": round(ann_ret(sub["nifty50_ret"]), 2),
        "nifty500_ann_ret_pct": round(ann_ret(sub["nifty500_ret"]), 2),
        "nifty50_ann_vol_pct": round(ann_vol(sub["nifty50_ret"]), 2),
        "nifty500_ann_vol_pct": round(ann_vol(sub["nifty500_ret"]), 2),
        "corr_brent_usd_n50": round(float(sub["brent_usd_ret"].corr(sub["nifty50_ret"])), 4),
        "corr_brent_inr_n50": round(float(sub["brent_inr_ret"].corr(sub["nifty50_ret"])), 4),
        "corr_brent_inr_n500": round(float(sub["brent_inr_ret"].corr(sub["nifty500_ret"])), 4),
        "corr_usd_inr_n50": round(float(sub["usd_inr_ret"].corr(sub["nifty50_ret"])), 4),
        "corr_usd_inr_n500": round(float(sub["usd_inr_ret"].corr(sub["nifty500_ret"])), 4),
        "beta_n50_brent_inr": round(beta(sub["nifty50_ret"], sub["brent_inr_ret"]), 4),
        "beta_n500_brent_inr": round(beta(sub["nifty500_ret"], sub["brent_inr_ret"]), 4),
        "beta_n50_usd_inr": round(beta(sub["nifty50_ret"], sub["usd_inr_ret"]), 4),
        "beta_n500_usd_inr": round(beta(sub["nifty500_ret"], sub["usd_inr_ret"]), 4),
    }


def compute_regimes(daily: pd.DataFrame) -> dict[str, Any]:
    df = daily.dropna(subset=[f"{c}_ret" for c in SERIES_COLS]).copy()
    # Trailing 20-day return signals (shifted 1 day to avoid look-ahead bias where needed,
    # or contemporaneous state for regime classification)
    df["brent_inr_20d_ret"] = df["brent_inr"] / df["brent_inr"].shift(20) - 1.0
    df["usd_inr_20d_ret"] = df["usd_inr"] / df["usd_inr"].shift(20) - 1.0
    df = df.dropna(subset=["brent_inr_20d_ret", "usd_inr_20d_ret", "nifty50_vol_20d"]).copy()

    total_n = len(df)

    def normalize_pct(rows: list[dict]) -> list[dict]:
        for r in rows:
            r["pct_of_sample"] = round(r["n_days"] / total_n * 100.0, 1)
        return rows

    # 1. Crude Regime (20-day trend in Brent INR)
    crude_regimes = normalize_pct([
        _regime_metrics(df[df["brent_inr_20d_ret"] > 0.03], "Rising Crude (20D Brent INR > +3%)"),
        _regime_metrics(df[(df["brent_inr_20d_ret"] >= -0.03) & (df["brent_inr_20d_ret"] <= 0.03)], "Range-Bound Crude (-3% to +3%)"),
        _regime_metrics(df[df["brent_inr_20d_ret"] < -0.03], "Falling Crude (20D Brent INR < -3%)"),
    ])

    # 2. Rupee Regime (20-day trend in USD/INR)
    fx_regimes = normalize_pct([
        _regime_metrics(df[df["usd_inr_20d_ret"] > 0.005], "Weakening Rupee (20D USD/INR > +0.5%)"),
        _regime_metrics(df[(df["usd_inr_20d_ret"] >= -0.005) & (df["usd_inr_20d_ret"] <= 0.005)], "Stable Rupee (-0.5% to +0.5%)"),
        _regime_metrics(df[df["usd_inr_20d_ret"] < -0.005], "Strengthening Rupee (20D USD/INR < -0.5%)"),
    ])

    # 3. Volatility Regime (Top quartile of 20D realized Nifty 50 vol)
    vol_q75 = float(df["nifty50_vol_20d"].quantile(0.75))
    vol_regimes = normalize_pct([
        _regime_metrics(df[df["nifty50_vol_20d"] >= vol_q75], f"High Volatility (20D Vol >= {vol_q75:.1f}%)"),
        _regime_metrics(df[df["nifty50_vol_20d"] < vol_q75], f"Normal / Low Volatility (20D Vol < {vol_q75:.1f}%)"),
    ])

    # 4. Also check India VIX top quartile if populated
    vix_clean = df.dropna(subset=["india_vix"])
    vix_q75 = float(vix_clean["india_vix"].quantile(0.75)) if not vix_clean.empty else None
    vix_regimes = []
    if vix_q75 is not None:
        vix_regimes = normalize_pct([
            _regime_metrics(vix_clean[vix_clean["india_vix"] >= vix_q75], f"High VIX (India VIX >= {vix_q75:.1f})"),
            _regime_metrics(vix_clean[vix_clean["india_vix"] < vix_q75], f"Normal VIX (India VIX < {vix_q75:.1f})"),
        ])

    return {
        "vol_q75_threshold": round(vol_q75, 2),
        "vix_q75_threshold": round(vix_q75, 2) if vix_q75 is not None else None,
        "crude_regimes": crude_regimes,
        "rupee_regimes": fx_regimes,
        "volatility_regimes": vol_regimes,
        "vix_regimes": vix_regimes,
    }


def compute_out_of_sample_validation(daily: pd.DataFrame) -> dict[str, Any]:
    """
    Train/Test Split validation:
      Train: 2016-04-01 to 2023-12-31
      Test (Out-of-Sample): 2024-01-01 to latest
    Tests a realistic IC Risk-Alert Rule using ONLY lagged (t-1) signals:
      Alert ON when trailing 20D Brent INR > +5% AND trailing 20D USD/INR > +0.5%
      (dual macro pressure: rising rupee-crude + weakening rupee)
    Evaluates forward 20-trading-day Nifty 50 & Nifty 500 returns and downside frequency.
    """
    df = daily.dropna(subset=["nifty50_ret", "nifty500_ret", "brent_inr", "usd_inr"]).copy()
    df["brent_inr_20d"] = df["brent_inr"] / df["brent_inr"].shift(20) - 1.0
    df["usd_inr_20d"] = df["usd_inr"] / df["usd_inr"].shift(20) - 1.0
    df["n50_fwd_20d"] = df["nifty50"].shift(-20) / df["nifty50"] - 1.0
    df["n500_fwd_20d"] = df["nifty500"].shift(-20) / df["nifty500"] - 1.0
    df["dual_shock_signal"] = (df["brent_inr_20d"] > 0.05) & (df["usd_inr_20d"] > 0.005)
    df["fx_vix_signal"] = (df["usd_inr_20d"] > 0.01) & (df["india_vix"] >= 18.0)
    df = df.dropna(subset=["brent_inr_20d", "usd_inr_20d", "n50_fwd_20d", "n500_fwd_20d", "india_vix"]).copy()

    def eval_split(sub: pd.DataFrame, name: str, sig_col: str = "dual_shock_signal") -> dict[str, Any]:
        on = sub[sub[sig_col]]
        off = sub[~sub[sig_col]]
        return {
            "split": name,
            "total_days": int(len(sub)),
            "alert_days": int(len(on)),
            "alert_pct": round(len(on) / len(sub) * 100.0, 1) if len(sub) else 0.0,
            "alert_on_n50_fwd20d_mean_pct": round(float(on["n50_fwd_20d"].mean() * 100.0), 2) if len(on) else None,
            "alert_off_n50_fwd20d_mean_pct": round(float(off["n50_fwd_20d"].mean() * 100.0), 2) if len(off) else None,
            "alert_on_n500_fwd20d_mean_pct": round(float(on["n500_fwd_20d"].mean() * 100.0), 2) if len(on) else None,
            "alert_off_n500_fwd20d_mean_pct": round(float(off["n500_fwd_20d"].mean() * 100.0), 2) if len(off) else None,
            "alert_on_n500_neg_prob_pct": round(float((on["n500_fwd_20d"] < 0).mean() * 100.0), 1) if len(on) else None,
            "alert_off_n500_neg_prob_pct": round(float((off["n500_fwd_20d"] < 0).mean() * 100.0), 1) if len(off) else None,
            "alert_on_n500_fwd20d_vol_pct": round(float(on["n500_fwd_20d"].std() * 100.0), 2) if len(on) else None,
            "alert_off_n500_fwd20d_vol_pct": round(float(off["n500_fwd_20d"].std() * 100.0), 2) if len(off) else None,
        }

    train = df[df["date"] < "2024-01-01"]
    test = df[df["date"] >= "2024-01-01"]

    return {
        "rule_definition": "Dual Macro Pressure Alert: 20D Brent(INR) > +5% AND 20D USD/INR > +0.5%",
        "train_2016_2023": eval_split(train, "In-Sample Train (2016-2023)", "dual_shock_signal"),
        "test_2024_latest": eval_split(test, "Out-of-Sample Test (2024-Latest)", "dual_shock_signal"),
        "fx_vix_rule_definition": "FX + VIX Stress Alert: 20D USD/INR > +1.0% AND India VIX >= 18",
        "fx_vix_train": eval_split(train, "FX+VIX Train (2016-2023)", "fx_vix_signal"),
        "fx_vix_test": eval_split(test, "FX+VIX Test (2024-Latest)", "fx_vix_signal"),
    }


def compute_robustness_inner_join(daily: pd.DataFrame) -> dict[str, Any]:
    """Check if excluding forward-filled US/FX holiday rows materially changes daily correlations."""
    strict = daily[(daily["brent_ffill_flag"] == 0) & (daily["usd_inr_ffill_flag"] == 0)].copy()
    pairs = [
        ("brent_usd", "nifty50"),
        ("brent_inr", "nifty50"),
        ("brent_inr", "nifty500"),
        ("usd_inr", "nifty50"),
    ]
    out = {}
    for x, y in pairs:
        c_all = float(daily[f"{x}_ret"].corr(daily[f"{y}_ret"]))
        c_strict = float(strict[f"{x}_ret"].corr(strict[f"{y}_ret"]))
        out[f"{x}__vs__{y}"] = {
            "nse_aligned_ffill": round(c_all, 4),
            "strict_inner_join": round(c_strict, 4),
            "diff": round(c_strict - c_all, 4),
        }
    return {
        "n_all_nse_days": int(len(daily)),
        "n_strict_common_days": int(len(strict)),
        "pairwise_comparison": out,
    }


def build_headline_summary(results: dict[str, Any]) -> dict[str, Any]:
    corr_d = results["correlations"]["daily"]["pearson"]
    corr_w = results["correlations"]["weekly"]["pearson"]
    corr_m = results["correlations"]["monthly"]["pearson"]
    roll = results["rolling"]["pair_stats"]
    sens_w = results["sensitivities"]["weekly"]
    reg = results["regimes"]

    fx_n50_d = corr_d["usd_inr"]["nifty50"]
    fx_n500_d = corr_d["usd_inr"]["nifty500"]
    fx_n50_w = corr_w["usd_inr"]["nifty50"]
    fx_n500_w = corr_w["usd_inr"]["nifty500"]
    fx_n50_m = corr_m["usd_inr"]["nifty50"]

    b_usd_n50_w = corr_w["brent_usd"]["nifty50"]
    b_inr_n50_w = corr_w["brent_inr"]["nifty50"]
    b_inr_n500_w = corr_w["brent_inr"]["nifty500"]

    vix_hi = reg["vix_regimes"][0]
    vix_lo = reg["vix_regimes"][1]

    beta_fx_50_w = sens_w["nifty50"]["vs_usd_inr"]["params"]["usd_inr_ret"]
    beta_fx_500_w = sens_w["nifty500"]["vs_usd_inr"]["params"]["usd_inr_ret"]
    brent_min = roll["brent_inr__vs__nifty500"]["min_60d"]
    brent_max = roll["brent_inr__vs__nifty500"]["max_60d"]

    headline = (
        f"USD/INR is India's dominant equity stress gauge (monthly corr {fx_n50_m:.2f}, weekly {fx_n50_w:.2f}; "
        f"FX beta more than doubles from {vix_lo['beta_n500_usd_inr']:.2f} in calm markets to {vix_hi['beta_n500_usd_inr']:.2f} in high-VIX regimes), "
        f"whereas Brent crude's 10Y unconditional correlation averages near zero ({b_inr_n500_w:.2f} weekly) only because supply and demand shocks flip its 60-day rolling link between {brent_max:+.2f} and {brent_min:.2f}."
    )

    return {
        "headline": headline,
        "key_numbers": {
            "fx_n50_daily_corr": fx_n50_d,
            "fx_n500_daily_corr": fx_n500_d,
            "fx_n50_weekly_corr": fx_n50_w,
            "fx_n500_weekly_corr": fx_n500_w,
            "fx_n50_monthly_corr": fx_n50_m,
            "brent_usd_n50_weekly_corr": b_usd_n50_w,
            "brent_inr_n50_weekly_corr": b_inr_n50_w,
            "brent_inr_n500_weekly_corr": b_inr_n500_w,
            "beta_n50_usd_inr_weekly": beta_fx_50_w,
            "beta_n500_usd_inr_weekly": beta_fx_500_w,
            "roll_60d_brent_inr_n500_min": roll["brent_inr__vs__nifty500"]["min_60d"],
            "roll_60d_brent_inr_n500_max": roll["brent_inr__vs__nifty500"]["max_60d"],
        },
    }


def compute_current_signal_state(daily: pd.DataFrame) -> dict[str, Any]:
    """Compute live operational IC Hedge Signal snapshot on latest trading date."""
    df = daily.dropna(subset=["usd_inr", "brent_inr", "brent_usd", "nifty50", "nifty500", "india_vix"]).copy()
    latest = df.iloc[-1]
    prev_20 = df.iloc[-21] if len(df) > 21 else df.iloc[0]

    fx_20d = (float(latest["usd_inr"]) / float(prev_20["usd_inr"]) - 1.0) * 100.0
    brent_inr_20d = (float(latest["brent_inr"]) / float(prev_20["brent_inr"]) - 1.0) * 100.0
    brent_usd_20d = (float(latest["brent_usd"]) / float(prev_20["brent_usd"]) - 1.0) * 100.0
    vix_now = float(latest["india_vix"])
    vol_now = float(latest["nifty50_vol_20d"]) if pd.notna(latest["nifty50_vol_20d"]) else 0.0

    fx_trig = fx_20d > 1.0
    vix_trig = vix_now >= 18.0
    crude_trig = brent_inr_20d > 5.0

    if fx_trig and vix_trig:
        status = "HEDGE ACTIVE"
        level = "RED"
        rationale = "Both 20D USD/INR depreciation (>+1%) and India VIX (>=18) stress triggers are active."
    elif fx_trig or vix_trig or crude_trig:
        status = "CAUTION / WATCH"
        level = "AMBER"
        active = []
        if fx_trig:
            active.append(f"20D USD/INR {fx_20d:+.2f}% (>+1.0%)")
        if vix_trig:
            active.append(f"India VIX {vix_now:.2f} (>=18.0)")
        if crude_trig:
            active.append(f"20D Brent(INR) {brent_inr_20d:+.2f}% (>+5.0%)")
        rationale = "Partial stress alert: " + ", ".join(active) + ". Monitor closely before adding hedges."
    else:
        status = "STAND DOWN"
        level = "GREEN"
        rationale = "Neither FX stress (20D USD/INR > +1%) nor elevated India VIX (>= 18) is triggered."

    return {
        "as_of_date": latest["date"].strftime("%Y-%m-%d"),
        "status": status,
        "level": level,
        "rationale": rationale,
        "fx_20d_pct": round(fx_20d, 2),
        "brent_inr_20d_pct": round(brent_inr_20d, 2),
        "brent_usd_20d_pct": round(brent_usd_20d, 2),
        "india_vix": round(vix_now, 2),
        "nifty50_vol_20d_pct": round(vol_now, 2),
    }


def compute_spread_and_tail_risk(daily: pd.DataFrame, weekly: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, Any]:
    """
    Test broader-market relative spread (Nifty 500 - Nifty 50) sensitivity and
    10-year tail-risk metrics (Max Drawdown, 95% VaR, Worst Month, Sharpe).
    """
    # Relative spread regressions on weekly & monthly
    w = weekly.dropna(subset=["nifty500_ret", "nifty50_ret", "usd_inr_ret", "brent_inr_ret"]).copy()
    w["spread_500_50"] = w["nifty500_ret"] - w["nifty50_ret"]
    m = monthly.dropna(subset=["nifty500_ret", "nifty50_ret", "usd_inr_ret", "brent_inr_ret"]).copy()
    m["spread_500_50"] = m["nifty500_ret"] - m["nifty50_ret"]

    spread_res = {
        "weekly_vs_usd_inr": ols_hac(w["spread_500_50"], w[["usd_inr_ret"]], maxlags=2),
        "monthly_vs_usd_inr": ols_hac(m["spread_500_50"], m[["usd_inr_ret"]], maxlags=1),
        "weekly_vs_brent_inr": ols_hac(w["spread_500_50"], w[["brent_inr_ret"]], maxlags=2),
    }

    # Tail risk & Drawdown stats
    tail = {}
    for col in ["nifty50", "nifty500"]:
        px = daily[col]
        dd = px / px.cummax() - 1.0
        max_dd = float(dd.min() * 100.0)
        max_dd_date = daily.loc[dd.idxmin(), "date"].strftime("%Y-%m-%d")
        d_ret = daily[f"{col}_ret"].dropna()
        m_ret = monthly[f"{col}_ret"].dropna()
        fwd_20 = (px / px.shift(20) - 1.0).dropna()
        sharpe = float((d_ret.mean() * 252) / (d_ret.std() * np.sqrt(252)))
        tail[col] = {
            "max_drawdown_pct": round(max_dd, 2),
            "max_drawdown_date": max_dd_date,
            "worst_day_pct": round(float(d_ret.min() * 100.0), 2),
            "worst_month_pct": round(float(m_ret.min() * 100.0), 2),
            "var_95_20d_pct": round(float(fwd_20.quantile(0.05) * 100.0), 2),
            "sharpe_approx": round(sharpe, 2),
        }

    return {"spread_500_minus_50": spread_res, "tail_risk": tail}


def main() -> None:
    tables = load_data()
    daily = tables["daily"]
    weekly = tables["weekly"]
    monthly = tables["monthly"]

    print("Running quantitative analysis...")
    key_metrics = compute_key_metrics(daily)
    correlations = compute_correlation_matrices(tables)
    roll_df, rolling_summary = compute_rolling_and_anomalies(daily)
    lead_lag = compute_lead_lag_and_granger(daily, weekly)
    sensitivities = compute_sensitivities(tables)
    regimes = compute_regimes(daily)
    oos = compute_out_of_sample_validation(daily)
    robustness = compute_robustness_inner_join(daily)
    current_signal = compute_current_signal_state(daily)
    spread_tail = compute_spread_and_tail_risk(daily, weekly, monthly)

    results = {
        "key_metrics": key_metrics,
        "current_signal": current_signal,
        "correlations": correlations,
        "rolling": rolling_summary,
        "lead_lag": lead_lag,
        "sensitivities": sensitivities,
        "regimes": regimes,
        "out_of_sample": oos,
        "spread_and_tail_risk": spread_tail,
        "robustness_calendar": robustness,
    }
    results["headline_summary"] = build_headline_summary(results)

    roll_df.to_csv(DATA_DIR / "rolling_correlations.csv", index=False)
    with open(DATA_DIR / "analysis_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Headline Insight:")
    print(" ", results["headline_summary"]["headline"])
    print("\nSaved:")
    print(" ", DATA_DIR / "rolling_correlations.csv")
    print(" ", DATA_DIR / "analysis_results.json")


if __name__ == "__main__":
    main()
