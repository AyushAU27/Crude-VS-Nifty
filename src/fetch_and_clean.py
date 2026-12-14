"""
Data Compilation, Alignment, and Cleaning Pipeline
=================================================
Fetches 10+ years of daily market data from Yahoo Finance public endpoints:
  - Brent Crude Oil Futures (BZ=F, USD/bbl)
  - USD/INR Exchange Rate (INR=X, INR per 1 USD)
  - Nifty 50 Price Return Index (^NSEI)
  - Nifty 500 Price Return Index (^CRSLDX)
  - India VIX (^INDIAVIX, auxiliary volatility regime series)

Aligns all series to the Indian equity (NSE) trading calendar, handles US/India
holiday mismatches transparently, validates outliers, constructs Brent in INR
(Brent_USD * USD_INR), computes simple and log returns across Daily, Weekly,
Monthly, and Annual frequencies, and exports CSV, multi-sheet Excel, Data
Dictionary, and Cleaning Log artifacts.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

START_DATE = "2016-01-01"  # Buffer before Apr 2016 so 60D/rolling windows & Apr 2016 returns are populated
ANALYSIS_START = "2016-04-01"

TICKERS = {
    "brent_usd": {
        "symbol": "BZ=F",
        "name": "Brent Crude Oil Futures",
        "unit": "USD per barrel",
        "source": "Yahoo Finance (ICE Brent Crude Front-Month Futures, BZ=F)",
    },
    "usd_inr": {
        "symbol": "INR=X",
        "name": "USD/INR Spot Exchange Rate",
        "unit": "INR per 1 USD",
        "source": "Yahoo Finance (FX Spot Rate, INR=X)",
    },
    "nifty50": {
        "symbol": "^NSEI",
        "name": "Nifty 50 Index (Price Return)",
        "unit": "Index Points",
        "source": "Yahoo Finance / NSE India (Nifty 50 Price Return Index, ^NSEI)",
    },
    "nifty500": {
        "symbol": "^CRSLDX",
        "name": "Nifty 500 Index (Price Return)",
        "unit": "Index Points",
        "source": "Yahoo Finance / NSE India (Nifty 500 Price Return Index, ^CRSLDX)",
    },
    "india_vix": {
        "symbol": "^INDIAVIX",
        "name": "India VIX Volatility Index",
        "unit": "Annualized % Implied Volatility",
        "source": "Yahoo Finance / NSE India (India VIX, ^INDIAVIX)",
    },
}


def download_series(symbol: str, start: str) -> pd.DataFrame:
    """Download daily OHLCV history from Yahoo Finance and return Close + Volume."""
    df = yf.download(
        symbol,
        start=start,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise RuntimeError(f"Failed to download data for ticker {symbol}")

    # Flatten MultiIndex columns if present (yfinance >= 0.2.40)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()
    df = df.rename(columns={date_col: "date"})

    # Prefer Close (Price Return index / spot / front-month settlement)
    out = df[["date", "Close"]].copy()
    out = out.rename(columns={"Close": "close"})
    out = out.dropna(subset=["date", "close"])
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    return out


def clean_single_series(
    df: pd.DataFrame,
    key: str,
    cleaning_log: list[dict],
) -> pd.DataFrame:
    """Apply sanity checks: non-positive removal, stale/spike checks."""
    raw_count = len(df)
    min_date = df["date"].min().strftime("%Y-%m-%d")
    max_date = df["date"].max().strftime("%Y-%m-%d")

    # Remove non-positive or NaN values
    df = df[df["close"] > 0].copy()
    non_pos_removed = raw_count - len(df)

    # Check extreme daily jumps (> 25% in absolute simple return) for audit transparency
    df["tmp_ret"] = df["close"].pct_change()
    extreme_mask = df["tmp_ret"].abs() > 0.25
    extreme_dates = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "close": round(float(row["close"]), 4),
            "pct_change": round(float(row["tmp_ret"] * 100), 2),
        }
        for _, row in df[extreme_mask].iterrows()
    ]

    # Specific check for known Yahoo INR=X single-day glitch (>10% FX move in a day)
    fx_glitches_fixed = 0
    if key == "usd_inr":
        glitch_mask = df["tmp_ret"].abs() > 0.08
        fx_glitches_fixed = int(glitch_mask.sum())
        if fx_glitches_fixed > 0:
            df.loc[glitch_mask, "close"] = np.nan
            df["close"] = df["close"].ffill()

    df = df.drop(columns=["tmp_ret"])
    cleaning_log.append(
        {
            "series": key,
            "symbol": TICKERS[key]["symbol"],
            "raw_rows": int(raw_count),
            "raw_start": min_date,
            "raw_end": max_date,
            "non_positive_removed": int(non_pos_removed),
            "fx_glitches_interpolated": fx_glitches_fixed,
            "extreme_moves_gt_25pct": extreme_dates,
            "clean_rows": int(len(df)),
        }
    )
    return df


def align_to_nse_calendar(
    series_map: dict[str, pd.DataFrame],
    cleaning_log: list[dict],
) -> tuple[pd.DataFrame, dict]:
    """
    Align all series to the NSE equity trading calendar (common dates where
    both Nifty 50 and Nifty 500 traded).

    Holiday handling rule:
      - Indian equity holidays (US/global market open, NSE closed): excluded from
        equity trading day table so equity returns are not artificially zero-padded.
      - US/UK market holidays (NSE open, Brent or FX missing): forward-filled up to
        2 trading days from prior global settlement; flagged explicitly in
        `brent_ffill_flag` and `usd_inr_ffill_flag` for full auditability.
    """
    n50 = series_map["nifty50"].rename(columns={"close": "nifty50"})
    n500 = series_map["nifty500"].rename(columns={"close": "nifty500"})

    # Inner join Nifty 50 and Nifty 500 for valid Indian equity trading days
    equity_cal = pd.merge(n50, n500, on="date", how="inner").sort_values("date")
    equity_cal = equity_cal.reset_index(drop=True)

    # Track unaligned counts for audit
    brent_raw = series_map["brent_usd"].rename(columns={"close": "brent_usd"})
    fx_raw = series_map["usd_inr"].rename(columns={"close": "usd_inr"})
    vix_raw = series_map["india_vix"].rename(columns={"close": "india_vix"})

    # Merge onto full union timeline first so ffill pulls latest prior global close
    # even if NSE was open right after a US holiday
    all_dates = pd.DataFrame(
        {
            "date": sorted(
                set(equity_cal["date"])
                | set(brent_raw["date"])
                | set(fx_raw["date"])
                | set(vix_raw["date"])
            )
        }
    )
    merged = (
        all_dates.merge(brent_raw, on="date", how="left")
        .merge(fx_raw, on="date", how="left")
        .merge(vix_raw, on="date", how="left")
        .sort_values("date")
    )

    merged["brent_ffill_flag"] = merged["brent_usd"].isna().astype(int)
    merged["usd_inr_ffill_flag"] = merged["usd_inr"].isna().astype(int)
    merged["vix_ffill_flag"] = merged["india_vix"].isna().astype(int)

    # Forward-fill global series up to 3 calendar slots (covers 1-2 day US/UK holidays/weekends)
    merged["brent_usd"] = merged["brent_usd"].ffill(limit=3)
    merged["usd_inr"] = merged["usd_inr"].ffill(limit=3)
    merged["india_vix"] = merged["india_vix"].ffill(limit=3)

    # Now restrict strictly to Indian NSE equity trading days
    aligned = equity_cal.merge(merged, on="date", how="left").sort_values("date")

    # Drop any leading rows before all 4 core series have started
    before_core_drop = len(aligned)
    aligned = aligned.dropna(
        subset=["brent_usd", "usd_inr", "nifty50", "nifty500"]
    ).reset_index(drop=True)

    # Derived series: Brent crude priced in Indian Rupees
    aligned["brent_inr"] = aligned["brent_usd"] * aligned["usd_inr"]

    # Record alignment statistics
    brent_on_nse_missing = int(aligned["brent_ffill_flag"].sum())
    fx_on_nse_missing = int(aligned["usd_inr_ffill_flag"].sum())
    vix_on_nse_missing = int(aligned["vix_ffill_flag"].sum())
    non_nse_brent_days = int(len(set(brent_raw["date"]) - set(aligned["date"])))
    non_nse_fx_days = int(len(set(fx_raw["date"]) - set(aligned["date"])))

    alignment_meta = {
        "calendar_basis": "Indian NSE Equity Trading Days (Nifty 50 & Nifty 500 common dates)",
        "total_aligned_days_with_buffer": int(len(aligned)),
        "leading_incomplete_rows_dropped": int(before_core_drop - len(aligned)),
        "nse_days_brent_ffilled": brent_on_nse_missing,
        "nse_days_usd_inr_ffilled": fx_on_nse_missing,
        "nse_days_vix_ffilled": vix_on_nse_missing,
        "global_brent_days_dropped_indian_holidays": non_nse_brent_days,
        "global_fx_days_dropped_indian_holidays": non_nse_fx_days,
    }
    cleaning_log.append({"alignment_summary": alignment_meta})
    return aligned, alignment_meta


def compute_returns(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute simple percentage returns and log returns across:
      - Daily (trading day)
      - Weekly (last trading day of week, W-FRI)
      - Monthly (last trading day of month, ME)
      - Annual (last trading day of year, YE)
    Filter final output tables to start from ANALYSIS_START (2016-04-01) while
    preserving buffer rows to compute exact Apr 2016 initial returns.
    """
    price_cols = ["brent_usd", "usd_inr", "brent_inr", "nifty50", "nifty500"]

    daily = df.copy()
    for col in price_cols:
        daily[f"{col}_ret"] = daily[col].pct_change()
        daily[f"{col}_log_ret"] = np.log(daily[col] / daily[col].shift(1))

    # 20-day annualized realized volatility (for regime classification alongside VIX)
    daily["nifty50_vol_20d"] = daily["nifty50_ret"].rolling(20).std() * np.sqrt(252) * 100
    daily["brent_inr_vol_20d"] = daily["brent_inr_ret"].rolling(20).std() * np.sqrt(252) * 100

    # Restrict to analysis period >= 2016-04-01
    daily_out = daily[daily["date"] >= ANALYSIS_START].copy().reset_index(drop=True)

    # Helper for lower-frequency resampled returns
    df_idx = daily.set_index("date")[price_cols]
    freq_map = {
        "weekly": "W-FRI",
        "monthly": "ME",
        "annual": "YE",
    }
    freq_tables = {"daily": daily_out}

    for name, rule in freq_map.items():
        resampled = df_idx.resample(rule).last().dropna(how="all")
        out = resampled.copy()
        for col in price_cols:
            out[f"{col}_ret"] = out[col].pct_change()
            out[f"{col}_log_ret"] = np.log(out[col] / out[col].shift(1))
        out = out.reset_index()
        out = out[out["date"] >= ANALYSIS_START].dropna(subset=["nifty50_ret"]).reset_index(drop=True)
        freq_tables[name] = out

    return freq_tables


def build_data_dictionary() -> pd.DataFrame:
    """Create a complete field-level Data Dictionary."""
    rows = [
        ("date", "Trading Date (YYYY-MM-DD)", "NSE Trading Calendar", "Aligned Indian equity trading day"),
        ("brent_usd", "USD / barrel", "Yahoo Finance (BZ=F)", "ICE Brent Crude front-month settlement price; forward-filled up to 3 slots on US/UK holidays"),
        ("usd_inr", "INR per 1 USD", "Yahoo Finance (INR=X)", "USD/INR spot exchange rate; forward-filled on global FX gaps"),
        ("brent_inr", "INR / barrel", "Derived (brent_usd * usd_inr)", "Brent crude price translated into Indian Rupees"),
        ("nifty50", "Index Points", "Yahoo Finance (^NSEI)", "Nifty 50 Price Return Index close (excludes dividend reinvestment)"),
        ("nifty500", "Index Points", "Yahoo Finance (^CRSLDX)", "Nifty 500 Price Return Index close (excludes dividend reinvestment)"),
        ("india_vix", "Annualized %", "Yahoo Finance (^INDIAVIX)", "NSE India VIX implied volatility index (auxiliary regime indicator)"),
        ("brent_ffill_flag", "Binary (0/1)", "Derived Cleaning Flag", "1 if Brent USD was forward-filled on an NSE open / US holiday day"),
        ("usd_inr_ffill_flag", "Binary (0/1)", "Derived Cleaning Flag", "1 if USD/INR was forward-filled on an NSE open day"),
        ("vix_ffill_flag", "Binary (0/1)", "Derived Cleaning Flag", "1 if India VIX was forward-filled on an NSE open day"),
        ("<series>_ret", "Decimal Return", "Derived: P_t / P_{t-1} - 1", "Simple percentage return at Daily / Weekly / Monthly / Annual frequency"),
        ("<series>_log_ret", "Log Return", "Derived: ln(P_t / P_{t-1})", "Continuously compounded log return at Daily / Weekly / Monthly / Annual frequency"),
        ("nifty50_vol_20d", "Annualized %", "Derived: 20D std * sqrt(252) * 100", "20-trading-day annualized realized volatility of Nifty 50 returns"),
        ("brent_inr_vol_20d", "Annualized %", "Derived: 20D std * sqrt(252) * 100", "20-trading-day annualized realized volatility of Brent (INR) returns"),
    ]
    return pd.DataFrame(rows, columns=["Field", "Unit", "Source / Formula", "Description"])


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    cleaning_log: list[dict] = []
    series_map: dict[str, pd.DataFrame] = {}

    print("Downloading public series from Yahoo Finance...")
    for key, meta in TICKERS.items():
        raw_df = download_series(meta["symbol"], START_DATE)
        raw_df.to_csv(RAW_DIR / f"{key}_raw.csv", index=False)
        cleaned = clean_single_series(raw_df, key, cleaning_log)
        series_map[key] = cleaned
        print(f"  {key} ({meta['symbol']}): {len(cleaned)} clean rows "
              f"[{cleaned['date'].min().date()} -> {cleaned['date'].max().date()}]")

    aligned_df, alignment_meta = align_to_nse_calendar(series_map, cleaning_log)
    freq_tables = compute_returns(aligned_df)
    data_dict = build_data_dictionary()

    # Save CSV outputs
    freq_tables["daily"].to_csv(DATA_DIR / "compiled_market_data.csv", index=False)
    freq_tables["weekly"].to_csv(DATA_DIR / "weekly_returns.csv", index=False)
    freq_tables["monthly"].to_csv(DATA_DIR / "monthly_returns.csv", index=False)
    freq_tables["annual"].to_csv(DATA_DIR / "annual_returns.csv", index=False)
    data_dict.to_csv(DATA_DIR / "data_dictionary.csv", index=False)

    # Summary stats sheet
    ret_cols = [c for c in freq_tables["daily"].columns if c.endswith("_ret") and not c.endswith("_log_ret")]
    summary_stats = freq_tables["daily"][ret_cols].describe().T.reset_index().rename(columns={"index": "series"})

    # Save multi-sheet Excel workbook
    excel_path = DATA_DIR / "compiled_dataset.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        freq_tables["daily"].to_excel(writer, sheet_name="Daily_Aligned", index=False)
        freq_tables["weekly"].to_excel(writer, sheet_name="Weekly_Returns", index=False)
        freq_tables["monthly"].to_excel(writer, sheet_name="Monthly_Returns", index=False)
        freq_tables["annual"].to_excel(writer, sheet_name="Annual_Returns", index=False)
        data_dict.to_excel(writer, sheet_name="Data_Dictionary", index=False)
        summary_stats.to_excel(writer, sheet_name="Summary_Stats", index=False)

        log_rows = []
        for entry in cleaning_log:
            if "series" in entry:
                log_rows.append({
                    "Series": entry["series"],
                    "Symbol": entry["symbol"],
                    "Raw_Rows": entry["raw_rows"],
                    "Raw_Start": entry["raw_start"],
                    "Raw_End": entry["raw_end"],
                    "Non_Pos_Removed": entry["non_positive_removed"],
                    "FX_Glitches_Fixed": entry["fx_glitches_interpolated"],
                    "Extreme_Moves_Count": len(entry["extreme_moves_gt_25pct"]),
                    "Clean_Rows": entry["clean_rows"],
                })
        pd.DataFrame(log_rows).to_excel(writer, sheet_name="Cleaning_Log", index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "analysis_start": ANALYSIS_START,
        "analysis_end": freq_tables["daily"]["date"].max().strftime("%Y-%m-%d"),
        "row_counts": {k: int(len(v)) for k, v in freq_tables.items()},
        "tickers": TICKERS,
        "cleaning_log": cleaning_log,
        "alignment_meta": alignment_meta,
    }
    with open(DATA_DIR / "cleaning_log.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nDataset compilation complete!")
    print(f"  Daily rows (>= {ANALYSIS_START}): {len(freq_tables['daily'])}")
    print(f"  Weekly rows: {len(freq_tables['weekly'])}, Monthly rows: {len(freq_tables['monthly'])}, Annual rows: {len(freq_tables['annual'])}")
    print(f"  Saved Excel: {excel_path}")


if __name__ == "__main__":
    main()
