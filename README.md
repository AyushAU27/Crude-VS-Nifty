# Crude, Rupee & Nifty Correlation Dashboard
LIVE LINK: https://crude-rupee-nifty.streamlit.app/

An institutional-grade empirical analysis and interactive dashboard evaluating 10+ years (April 2016 – Present) of co-movement between **Brent Crude (USD & INR)**, **USD/INR**, **Nifty 50**, and **Nifty 500** for Investment Committee hedging and rebalancing decisions.

## Project Structure
- `src/fetch_and_clean.py` — Downloads public market series (`BZ=F`, `INR=X`, `^NSEI`, `^CRSLDX`, `^INDIAVIX`), aligns to the NSE trading calendar, cleans FX glitches/holidays, derives `brent_inr`, and exports CSV, multi-sheet Excel (`data/compiled_dataset.xlsx`), `data/data_dictionary.csv`, and `data/cleaning_log.json`.
- `src/analyze_markets.py` — Computes multi-frequency correlation matrices (Daily, Weekly, Monthly, Annual), 60D/180D rolling correlations, structural anomalies, lead-lag cross-correlations (-20 to +20 days), Granger causality tests, Newey-West HAC OLS betas, regime splits, and out-of-sample hedge rule validation (`data/analysis_results.json`).
- `src/nlq_engine.py` — Audit-verified Natural Language Question engine supporting offline deterministic mode plus optional live **xAI Grok** (or Groq/OpenAI) LLM synthesis strictly grounded in computed statistics.
- `notebooks/Crude_Rupee_Nifty_Colab_Pipeline.ipynb` — Single self-contained Google Colab notebook reproducing the full 5-step pipeline end-to-end.
- `app.py` — Interactive **Streamlit** dashboard.
- `src/build_standalone_html.py` — Generates a standalone, zero-setup interactive HTML dashboard (`outputs/Crude_Rupee_Nifty_Dashboard.html`).
- `src/generate_deliverables.py` — Generates high-resolution report charts, the **One-Page Insight Brief**, **AI Usage Note**, **10-Minute Executive Presentation (`.pptx`)**, and **Q&A Defense Guide**.

## Reproducing Everything From Scratch
```bash
pip install -r requirements.txt
python src/fetch_and_clean.py
python src/analyze_markets.py
python src/build_standalone_html.py
python src/generate_deliverables.py
streamlit run app.py
```
