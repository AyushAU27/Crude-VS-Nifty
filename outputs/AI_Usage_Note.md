# AI Usage & Verification Note

## 1. Philosophy: Meaningful AI, Zero Unverified Numbers
In financial decision support, AI adds value when it accelerates structural synthesis, event attribution, and natural-language exploration — **never** when it invents statistics. Accordingly, every quantitative number in this project is computed deterministically in Python (`pandas`, `scipy`, `statsmodels`), while AI workflows were applied in three targeted areas with explicit verification controls.

## 2. Where AI Was Used
1. **Macro Event Timeline Curation & Anomaly Attribution**
   - *Use Case:* Identifying key global and Indian macro shocks over 2016–2026 (e.g., Demonetization Nov 2016, Brent $85 & IL&FS Oct 2018, COVID-19 Mar 2020, Russia-Ukraine War Mar 2022, Fed/RBI FX Intervention Oct 2022, India Election Vol Jun 2024, Global Tariff Selloff Apr 2025) to annotate the 10-year rolling correlation chart.
   - *Approach:* Structured macro-history prompts generating candidate shock dates and economic transmission hypotheses (supply vs. demand oil shocks, FX intervention regimes).
   - *Verification:* Each proposed event date was snapped programmatically to the nearest actual NSE trading day in `compiled_market_data.csv`, and the actual observed Brent price, USD/INR rate, and 60-day rolling correlation (`brent_inr__vs__nifty500_60d`) were extracted and cross-checked against statistical Z-score anomalies (`|z| >= 1.8`).
2. **Audit-Verified Natural Language Question (NLQ) Engine (`src/nlq_engine.py`)**
   - *Use Case:* Enabling Investment Committee members to ask plain-English questions directly inside both the Streamlit and standalone HTML dashboards (e.g., *"What was the 60-day correlation between crude and Nifty 500 in March 2022?"* or *"Is crude priced in INR a better signal than crude in USD?"*).
   - *Approach:* Intent-and-entity parser mapping natural language queries (target series pair, rolling window `60D/180D`, return frequency, month/year date slices, and statistical metric) to deterministic computation routines over `compiled_market_data.csv` and `analysis_results.json`.
   - *Verification:* Every NLQ answer renders an **Audit Verification Trail** specifying the exact source file, column/metric key, date range, and sample count (`N`). No free-form LLM number generation is permitted in the output layer.
3. **Methodology Brainstorming & Out-of-Sample Regime Rule Design**
   - *Use Case:* Structuring candidate statistical checks (Newey-West HAC regressions, rolling regime splits) and designing IC hedging rules across a strict chronological train/test split (`2016–2023` train vs. `2024–2026` out-of-sample test).
   - *Verification:* Every pipeline was implemented and executed end-to-end in Python against live Yahoo Finance public feeds (`BZ=F`, `INR=X`, `^NSEI`, `^CRSLDX`, `^INDIAVIX`). During testing, we explicitly caught and documented that a naive `Brent(INR) + USD/INR` rule worked in-sample (`2016–2023`) but failed out-of-sample (`2024–2026`), leading us to refine and validate the `USD/INR + India VIX` stress filter instead.

## 3. Summary of Verification Checks Performed
- **Calendar Robustness Check:** Verified daily correlations under NSE-aligned forward-filling (`N=2,630`) vs. strict common-day inner join (`N=2,555`); max difference `< 0.005`.
- **Distributional Robustness Check:** Cross-checked Pearson simple-return correlations against Spearman rank correlations and log-return correlations across Daily, Weekly, Monthly, and Annual frequencies.
- **Single Source of Truth:** All charts, KPI cards, the One-Page Insight Brief, and the 10-minute presentation deck read from `data/analysis_results.json` to eliminate transcription errors.