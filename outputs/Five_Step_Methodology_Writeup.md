# Five-Step Methodology & Technical Write-Up

This document records each of the five required workflow stages from raw public data ingestion through Investment Committee presentation.

---

## Step 1 — Compile and Align (`src/fetch_and_clean.py`)
- **Public Sources (April 2016 – December 2026):**
  - Brent Crude Oil Futures (`BZ=F`, USD/barrel): 2,754 raw daily closes (`2016-01-04` to `2026-12-14`)
  - USD/INR Spot Rate (`INR=X`, INR/USD): 2,849 raw daily closes (`2016-01-01` to `2026-12-14`)
  - Nifty 50 Price Return Index (`^NSEI`): 2,697 raw daily closes (`2016-01-04` to `2026-12-14`)
  - Nifty 500 Price Return Index (`^CRSLDX`): 2,694 raw daily closes (`2016-01-01` to `2026-12-14`)
  - India VIX (`^INDIAVIX`, auxiliary volatility series): 2,684 raw daily closes (`2016-01-01` to `2026-12-14`)
- **Cleaning & Sanity Checks:** Verified zero non-positive prices (`0` removed across all 5 series), zero single-day FX feed glitches (`>8%`), and audited extreme daily moves (`>25%`) — occurring only in `^INDIAVIX` on verified shock/election dates (Mar 2020 COVID, Feb 2022 Ukraine invasion, Jun 2024 election, Aug 2024 yen carry unwind, Apr 2025 tariff shock).
- **Holiday Alignment:** Anchored to the Indian NSE trading calendar (`2,630` trading days from `2016-04-01` to `2026-12-14`). Non-NSE global days (`137` Brent days, `163` FX days) were excluded so equity returns are never artificially zero-padded. When NSE was open during US/UK holidays, Brent (`71` analysis-window days; `73` including 2 Jan–Mar 2016 warm-up buffer days) and USD/INR (`4` days) were forward-filled from prior settlements and flagged (`brent_ffill_flag`, `usd_inr_ffill_flag`). Strict inner-join robustness check (`N=2,555`) confirmed daily correlations change by `<0.005`.
- **Derived Series & Index Type:** Computed `brent_inr = brent_usd * usd_inr`. Price Return indices were used because public daily feeds exclude dividends; ~1.2–1.5% annual dividend yield does not affect short-horizon return correlations or OLS betas (documented in `data/data_dictionary.csv` and dashboard Data Notes).

## Step 2 — Transform (`src/fetch_and_clean.py`)
- Computed both simple percentage returns (`P_t / P_{t-1} - 1`) and continuously compounded log returns (`ln(P_t / P_{t-1})`) across four frequencies to eliminate spurious trend correlation:
  - **Daily:** `2,630` observations
  - **Weekly (W-FRI):** `560` observations
  - **Monthly (Month-End):** `129` observations
  - **Annual (Year-End):** `10` observations

## Step 3 — Analyse (`src/analyze_markets.py`)
1. **Multi-Frequency Correlation Matrices:** Computed Pearson, Spearman rank, and Log-return correlations plus exact two-sided p-values across all four frequencies. USD/INR equity correlation strengthens monotonically (`-0.14` daily → `-0.35` weekly → `-0.52` monthly → `-0.77`/`-0.80` annual), while Brent averages near zero (`-0.01` weekly).
2. **Rolling Correlations & Anomaly Detection:** Computed 60-day and 180-day rolling correlations (`data/rolling_correlations.csv`) and Z-score anomaly spikes (`|z| >= 1.8`), revealing Brent(INR)–Nifty 500 swinging between `+0.70` (Mar 2020) and `-0.58` (Jun 2026), while USD/INR–Nifty 50 remained negative in `87.1%` of 60-day windows.
3. **Lead-Lag & Granger Causality:** Tested lags `-20` to `+20` trading days (and `-6` to `+6` weeks) plus lags `1..5` Granger SSR F-tests. USD/INR impact peaks at Lag 0; Brent's slight Lag +1 (`+0.074`) reflects overnight US/ICE settlement after NSE closes (`15:30 IST`). Bidirectional Granger significance (`p < 0.001`) reflects global risk-appetite clustering.
4. **Regime & Nifty 50 vs. Nifty 500 Sensitivity:** Ran Newey-West HAC OLS (`single-factor` & `two-factor`) and regime splits (Rising/Falling Crude, Weak/Strong INR, High/Low Volatility & India VIX). Under High VIX (`>=18.1`), Nifty 500 annualized return falls to `-7.67%` and FX beta more than doubles (`-0.23 → -0.56`). Naive `Brent × USD/INR` multiplication suffers volatility dominance (`41.6%` vs `6.1%`), whereas Two-Factor OLS reaches `31.1%` (Nifty 50) and `29.6%` (Nifty 500) monthly $R^2$.

## Step 4 — Use AI Meaningfully (`src/nlq_engine.py`, `outputs/AI_Usage_Note.md`)
- Curated and snapped macro shock events to exact NSE trading dates, implemented an audit-verified Natural Language Question engine inside both dashboards, and executed chronological train/test (`2016–2023` vs `2024–2026`) validation of candidate IC hedging rules — catching that the naive Crude+FX rule broke down out-of-sample while the `USD/INR + India VIX` stress filter retained downside separation.

## Step 5 — Present (`app.py`, `outputs/Crude_Rupee_Nifty_Dashboard.html`, `outputs/One_Page_Insight_Brief.md`, `outputs/Crude_Rupee_Nifty_Presentation.pptx`)
- Structured every presentation layer headline-first with latest KPIs, interactive multi-horizon heatmaps, annotated 10-year rolling correlations, lead-lag bars, regime tables, NLQ box, and concrete IC hedging rules.