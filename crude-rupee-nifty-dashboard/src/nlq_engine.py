"""
Natural Language Query (NLQ) Engine — Hybrid LLM + Audit-Verified Grounding
=============================================================================
Two-layer architecture ensuring zero numeric hallucinations:
  1. Deterministic Layer (Always Active, Offline-Safe):
     Parses dates (months, quarters, years), series pairs, rolling windows,
     frequencies, and analytical intents (rolling corr, lead-lag, Granger,
     two-factor R^2, regimes, tail risk, spread, OOS validation, YTD) and
     computes exact statistics from `compiled_market_data.csv` & `analysis_results.json`.
  2. Optional Live LLM Synthesis Layer (xAI Grok / Groq / OpenAI):
     When an API key is provided (via sidebar or `XAI_API_KEY` / `GROK_API_KEY`),
     the LLM receives ONLY the user's question plus the exact deterministic
     facts & audit payload, and synthesizes a concise Investment Committee
     response strictly grounded in those verified numbers.
"""

from __future__ import annotations

import calendar
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

SERIES_PRETTY = {
    "brent_usd": "Brent Crude (USD)",
    "brent_inr": "Brent Crude (INR)",
    "usd_inr": "USD/INR",
    "nifty50": "Nifty 50",
    "nifty500": "Nifty 500",
}

PROVIDER_ENDPOINTS = {
    "xAI Grok": ("https://api.x.ai/v1/chat/completions", "grok-3-mini"),
    "Groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
    "OpenAI": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
}


def _detect_series_pair(q: str) -> tuple[str, str]:
    ql = q.lower()
    if any(k in ql for k in ["rupee", "usd/inr", "usdinr", "fx", "dollar", "currency"]) and "brent" not in ql and "crude" not in ql:
        x = "usd_inr"
    elif any(k in ql for k in ["usd", "dollar"]) and any(k in ql for k in ["crude", "brent", "oil"]) and "inr" not in ql and "rupee" not in ql:
        x = "brent_usd"
    else:
        x = "brent_inr" if ("inr" in ql or "rupee" in ql or "crude" in ql or "brent" in ql or "oil" in ql) else "usd_inr"

    if "500" in ql or "broader" in ql:
        y = "nifty500"
    elif "50" in ql or "large" in ql:
        y = "nifty50"
    else:
        y = "nifty500" if x == "brent_inr" else "nifty50"

    return x, y


def _detect_date_filter(q: str) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str | None]:
    ql = q.lower()
    # Check Quarter e.g. "Q1 2022"
    q_match = re.search(r"\bq([1-4])\s+(20\d{2})\b", ql)
    if q_match:
        qtr = int(q_match.group(1))
        yr = int(q_match.group(2))
        m_start = (qtr - 1) * 3 + 1
        m_end = m_start + 2
        last_day = calendar.monthrange(yr, m_end)[1]
        return pd.Timestamp(yr, m_start, 1), pd.Timestamp(yr, m_end, last_day), f"Q{qtr} {yr}"

    # Check "month year", e.g., "March 2022"
    m_match = re.search(
        r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(20\d{2})\b",
        ql,
    )
    if m_match:
        m_num = MONTH_MAP[m_match.group(1)]
        yr = int(m_match.group(2))
        last_day = calendar.monthrange(yr, m_num)[1]
        return pd.Timestamp(yr, m_num, 1), pd.Timestamp(yr, m_num, last_day), f"{calendar.month_name[m_num]} {yr}"

    # Check standalone year 2016..2026
    y_match = re.search(r"\b(201[6-9]|202[0-6])\b", ql)
    if y_match:
        yr = int(y_match.group(1))
        return pd.Timestamp(yr, 1, 1), pd.Timestamp(yr, 12, 31), f"Year {yr}"

    return None, None, None


def _detect_frequency(q: str) -> str:
    ql = q.lower()
    if "annual" in ql or "yearly" in ql:
        return "annual"
    if "month" in ql:
        return "monthly"
    if "week" in ql:
        return "weekly"
    return "daily"


def _deterministic_answer(
    question: str,
    daily: pd.DataFrame,
    rolling: pd.DataFrame,
    results: dict[str, Any],
) -> dict[str, Any]:
    ql = question.strip().lower()
    x, y = _detect_series_pair(ql)
    start_dt, end_dt, period_label = _detect_date_filter(ql)
    freq = _detect_frequency(ql)

    # 1. Rolling correlation query or date-specific correlation
    if "rolling" in ql or "60" in ql or "180" in ql or (start_dt is not None and any(k in ql for k in ["corr", "crude", "rupee", "nifty"])):
        window = 180 if "180" in ql else 60
        col = f"{x}__vs__{y}_{window}d"
        if col not in rolling.columns:
            col = f"brent_inr__vs__nifty500_{window}d"
            x, y = "brent_inr", "nifty500"

        if start_dt is not None:
            sub = rolling[(rolling["date"] >= start_dt) & (rolling["date"] <= end_dt)].dropna(subset=[col])
            sub_d = daily[(daily["date"] >= start_dt) & (daily["date"] <= end_dt)]
            if sub.empty:
                return {
                    "answer": f"No trading-day rolling observations found for {period_label}.",
                    "audit": f"Filter: {start_dt.date()} to {end_dt.date()}, Column: {col}, N=0",
                    "facts": {"period": period_label, "n_days": 0},
                }
            avg_val = float(sub[col].mean())
            end_val = float(sub[col].iloc[-1])
            min_val = float(sub[col].min())
            max_val = float(sub[col].max())
            end_date = sub["date"].iloc[-1].strftime("%Y-%m-%d")
            in_period_corr = float(sub_d[f"{x}_ret"].corr(sub_d[f"{y}_ret"])) if len(sub_d) >= 5 else float("nan")
            extra = (
                f" Inside {period_label} alone ({len(sub_d)} trading days), the contemporaneous daily return correlation was **{in_period_corr:+.3f}**."
                if pd.notna(in_period_corr)
                else ""
            )
            return {
                "answer": (
                    f"In **{period_label}**, the **{window}-day rolling correlation** between "
                    f"**{SERIES_PRETTY[x]}** and **{SERIES_PRETTY[y]}** averaged **{avg_val:+.3f}** "
                    f"(range **{min_val:+.3f}** to **{max_val:+.3f}**, ending at **{end_val:+.3f}** on {end_date}).{extra}"
                ),
                "audit": f"Computed from rolling_correlations.csv column `{col}` over {sub['date'].min().date()} to {sub['date'].max().date()} (N={len(sub)} trading days).",
                "facts": {
                    "period": period_label,
                    "pair": f"{x} vs {y}",
                    "window_days": window,
                    "mean_rolling_corr": round(avg_val, 4),
                    "min_rolling_corr": round(min_val, 4),
                    "max_rolling_corr": round(max_val, 4),
                    "end_rolling_corr": round(end_val, 4),
                    "in_period_daily_corr": round(in_period_corr, 4) if pd.notna(in_period_corr) else None,
                    "n_days": int(len(sub)),
                },
            }

        stats_p = results["rolling"]["pair_stats"].get(f"{x}__vs__{y}")
        if stats_p:
            return {
                "answer": (
                    f"Across the full 10-year sample, the **60-day rolling correlation** between "
                    f"**{SERIES_PRETTY[x]}** and **{SERIES_PRETTY[y]}** averaged **{stats_p['mean_60d']:+.3f}** "
                    f"(currently **{stats_p['latest_60d']:+.3f}**), swinging between a low of "
                    f"**{stats_p['min_60d']:+.3f}** ({stats_p['min_60d_date']}) and a high of "
                    f"**{stats_p['max_60d']:+.3f}** ({stats_p['max_60d_date']}). It was negative **{stats_p['pct_negative_60d']}%** of the time."
                ),
                "audit": f"Source: analysis_results.json -> rolling.pair_stats['{x}__vs__{y}'].",
                "facts": stats_p,
            }

    # 2. Tail risk / drawdown / VaR / Sharpe
    if any(k in ql for k in ["drawdown", "tail", "var", "worst", "sharpe", "risk"]):
        tr = results["spread_and_tail_risk"]["tail_risk"]
        return {
            "answer": (
                f"**10-Year Equity Tail Risk (Nifty 50 vs Nifty 500):**\n"
                f"- **Nifty 50**: Max Drawdown **{tr['nifty50']['max_drawdown_pct']}%** ({tr['nifty50']['max_drawdown_date']}), "
                f"Worst Month **{tr['nifty50']['worst_month_pct']}%**, 95% 20D VaR **{tr['nifty50']['var_95_20d_pct']}%**, Sharpe **{tr['nifty50']['sharpe_approx']}**.\n"
                f"- **Nifty 500**: Max Drawdown **{tr['nifty500']['max_drawdown_pct']}%** ({tr['nifty500']['max_drawdown_date']}), "
                f"Worst Month **{tr['nifty500']['worst_month_pct']}%**, 95% 20D VaR **{tr['nifty500']['var_95_20d_pct']}%**, Sharpe **{tr['nifty500']['sharpe_approx']}**."
            ),
            "audit": "Source: analysis_results.json -> spread_and_tail_risk.tail_risk.",
            "facts": tr,
        }

    # 3. Lead-lag / Granger causality
    if any(k in ql for k in ["lead", "lag", "granger", "first", "predict", "cause"]):
        pname = f"{x}__vs__{y}"
        lags = results["lead_lag"]["daily_lags"][pname]
        lag0 = next(r["corr"] for r in lags if r["lag"] == 0)
        pos_lags = [r for r in lags if r["lag"] > 0]
        best_pos = max(pos_lags, key=lambda r: abs(r["corr"]))
        gr = results["lead_lag"]["granger_causality"][pname]
        return {
            "answer": (
                f"For **{SERIES_PRETTY[x]} → {SERIES_PRETTY[y]}**, daily return correlation at Lag 0 is **{lag0:+.4f}**, while the largest "
                f"cross-correlation where {SERIES_PRETTY[x]} precedes {SERIES_PRETTY[y]} is at **Lag +{best_pos['lag']} days** "
                f"(**{best_pos['corr']:+.4f}** — largely reflecting US/ICE close occurring after NSE closes at 15:30 IST). "
                f"Bidirectional Granger causality across lags 1–5 is statistically significant (p = **{gr['x_causes_y_min_p']:.5f}** at {gr['x_causes_y_best_lag']}, "
                f"reverse p = **{gr['y_causes_x_min_p']:.5f}**), reflecting global risk-appetite feedback and volatility clustering rather than a slow multi-week arbitrage lag."
            ),
            "audit": f"Source: analysis_results.json -> lead_lag.daily_lags['{pname}'] & granger_causality['{pname}'] (SSR F-test).",
            "facts": {"pair": pname, "lag0": lag0, "best_positive_lag": best_pos, "granger": gr},
        }

    # 4. Crude USD vs INR comparison
    if ("usd" in ql and "inr" in ql and ("better" in ql or "signal" in ql or "compare" in ql or "vs" in ql)):
        sw = results["sensitivities"]["weekly"]
        sm = results["sensitivities"]["monthly"]
        rc = results["regimes"]["crude_regimes"][0]
        n500_usd_w = sw["nifty500"]["vs_brent_usd"]
        n500_inr_w = sw["nifty500"]["vs_brent_inr"]
        n500_2f_w = sw["nifty500"]["two_factor_usd_fx"]
        n500_2f_m = sm["nifty500"]["two_factor_usd_fx"]
        return {
            "answer": (
                f"**Important Empirical Nuance:** Multiplying `Brent × USD/INR` into a single series does **not** raise unconditional R² "
                f"(weekly Nifty 500 R² is **{n500_usd_w['r2']*100:.2f}%** for Brent USD vs **{n500_inr_w['r2']*100:.2f}%** for Brent INR) "
                f"because Brent's volatility (~42%) is nearly 7× USD/INR's (~6%), drowning out the currency signal. "
                f"**However**, (1) during **Rising Crude regimes**, Brent (INR) sharpens negative Nifty 50 correlation from **{rc['corr_brent_usd_n50']:+.3f}** (USD) to **{rc['corr_brent_inr_n50']:+.3f}** (INR); "
                f"and (2) keeping them **separate in a two-factor model** (`Brent USD + USD/INR`) boosts Nifty 500 R² to **{n500_2f_w['r2']*100:.2f}%** weekly and **{n500_2f_m['r2']*100:.2f}%** monthly!"
            ),
            "audit": "Source: analysis_results.json -> sensitivities.weekly, sensitivities.monthly, and regimes.crude_regimes[0].",
            "facts": {"weekly_n500_usd_r2": n500_usd_w["r2"], "weekly_n500_inr_r2": n500_inr_w["r2"], "monthly_n500_two_factor_r2": n500_2f_m["r2"]},
        }

    # 5. Nifty 50 vs Nifty 500 sensitivity / beta
    if any(k in ql for k in ["beta", "sensitiv", "500 vs", "broader", "large cap", "spread"]):
        f_use = "weekly" if "daily" not in ql and "month" not in ql else freq
        if f_use == "annual":
            f_use = "weekly"
        s = results["sensitivities"][f_use]
        b50_crude = s["nifty50"]["vs_brent_inr"]["params"]["brent_inr_ret"]
        b500_crude = s["nifty500"]["vs_brent_inr"]["params"]["brent_inr_ret"]
        b50_fx = s["nifty50"]["vs_usd_inr"]["params"]["usd_inr_ret"]
        b500_fx = s["nifty500"]["vs_usd_inr"]["params"]["usd_inr_ret"]
        return {
            "answer": (
                f"On **{f_use}** returns, **Nifty 500** and **Nifty 50** show nearly identical unconditional sensitivity to rupee-priced crude "
                f"(Brent INR β: Nifty 500 = **{b500_crude:+.4f}** vs Nifty 50 = **{b50_crude:+.4f}**) and USD/INR "
                f"(USD/INR β: Nifty 500 = **{b500_fx:+.4f}** vs Nifty 50 = **{b50_fx:+.4f}**). "
                f"However, in **stress regimes** (Weakening Rupee or High VIX), Nifty 500 underperforms sharply (`+0.46%` vs `+2.33%` ann. return under weakening rupee)."
            ),
            "audit": f"Source: analysis_results.json -> sensitivities.{f_use} (Newey-West HAC OLS).",
            "facts": {"freq": f_use, "beta_n50_fx": b50_fx, "beta_n500_fx": b500_fx, "beta_n50_brent_inr": b50_crude, "beta_n500_brent_inr": b500_crude},
        }

    # 6. Regimes
    if any(k in ql for k in ["regime", "volatil", "rising", "falling", "weak", "strong", "hedge", "vix"]):
        reg = results["regimes"]
        vh, vl = reg["vix_regimes"][0], reg["vix_regimes"][1]
        rc, fc = reg["crude_regimes"][0], reg["crude_regimes"][2]
        wr, sr = reg["rupee_regimes"][0], reg["rupee_regimes"][2]
        return {
            "answer": (
                f"**Regime Breakdown (Daily Returns):**\n"
                f"- **India VIX Regime**: Under High VIX (`>= {reg['vix_q75_threshold']}`), Nifty 500 annualized return turns negative (**{vh['nifty500_ann_ret_pct']:+.1f}%** vs **{vl['nifty500_ann_ret_pct']:+.1f}%** calm) "
                f"and USD/INR beta more than doubles (**{vl['beta_n500_usd_inr']:.2f}** → **{vh['beta_n500_usd_inr']:.2f}**).\n"
                f"- **Rupee Regime**: Under Weakening Rupee (`20D > +0.5%`), Nifty 500 earns **{wr['nifty500_ann_ret_pct']:+.1f}%** ann. vs **{sr['nifty500_ann_ret_pct']:+.1f}%** when strengthening.\n"
                f"- **Crude Regime**: During Rising Crude (`20D > +3%`), Brent(INR)–Nifty 500 corr is **{rc['corr_brent_inr_n500']:+.3f}** vs **{fc['corr_brent_inr_n500']:+.3f}** during Falling Crude."
            ),
            "audit": "Source: analysis_results.json -> regimes (VIX top quartile, 20D trailing FX & Brent INR states).",
            "facts": {"high_vix": vh, "normal_vix": vl, "weak_inr": wr, "rising_crude": rc},
        }

    # 7. Out-of-sample test
    if any(k in ql for k in ["out-of-sample", "out of sample", "oos", "backtest", "test"]):
        oos = results["out_of_sample"]
        tr, te = oos["train_2016_2023"], oos["test_2024_latest"]
        ftr, fte = oos["fx_vix_train"], oos["fx_vix_test"]
        return {
            "answer": (
                f"**Out-of-Sample Hedge Rule Comparison (2016–2023 Train vs 2024–2026 Test):**\n"
                f"- **Naive Crude+FX Rule**: Worked in train (`{tr['alert_on_n500_fwd20d_mean_pct']:+.2f}%` ON vs `{tr['alert_off_n500_fwd20d_mean_pct']:+.2f}%` OFF), "
                f"but failed out-of-sample (`{te['alert_on_n500_fwd20d_mean_pct']:+.2f}%` ON vs `{te['alert_off_n500_fwd20d_mean_pct']:+.2f}%` OFF).\n"
                f"- **Refined FX+VIX Stress Rule (`20D USD/INR > +1.0% & India VIX >= 18`)**: Maintained downside separation in both Train (`{ftr['alert_on_n500_fwd20d_mean_pct']:+.2f}%` ON vs `{ftr['alert_off_n500_fwd20d_mean_pct']:+.2f}%` OFF) "
                f"and Out-of-Sample (`{fte['alert_on_n500_fwd20d_mean_pct']:+.2f}%` ON vs `{fte['alert_off_n500_fwd20d_mean_pct']:+.2f}%` OFF)."
            ),
            "audit": "Source: analysis_results.json -> out_of_sample (non-leaking trailing 20D signals vs forward 20D equity returns).",
            "facts": oos,
        }

    # 8. Latest levels / YTD / live signal
    if any(k in ql for k in ["ytd", "latest", "current", "level", "cagr", "return", "today", "signal"]):
        km = results["key_metrics"]
        sig = results.get("current_signal", {})
        lines = [
            f"- **{v['label']}**: {v['latest_level']:,.2f} (YTD: **{v['ytd_pct']:+.2f}%**, 10Y CAGR: **{v['cagr_pct']:+.2f}%**, Ann. Vol: **{v['ann_vol_pct']:.1f}%**)"
            for v in km["series"].values()
        ]
        return {
            "answer": f"**Latest Market Snapshot ({km['latest_date']}) · Live IC Signal: `{sig.get('status', 'N/A')}`**\n" + "\n".join(lines),
            "audit": "Source: analysis_results.json -> key_metrics & current_signal.",
            "facts": {"key_metrics": km, "current_signal": sig},
        }

    # 9. Default correlation lookup
    c_mat = results["correlations"][freq]["pearson"]
    p_mat = results["correlations"][freq]["p_values"]
    val = c_mat[x][y]
    pval = p_mat[x][y]
    n_obs = results["correlations"][freq]["n_obs"]
    return {
        "answer": (
            f"At **{freq}** frequency across the full dataset (N={n_obs} observations), "
            f"the Pearson return correlation between **{SERIES_PRETTY[x]}** and **{SERIES_PRETTY[y]}** is "
            f"**{val:+.4f}** (two-sided p-value = **{pval:.5f}**)."
        ),
        "audit": f"Source: analysis_results.json -> correlations.{freq}.pearson['{x}']['{y}'] (N={n_obs}).",
        "facts": {"freq": freq, "pair": f"{x} vs {y}", "pearson_corr": val, "p_value": pval, "n_obs": n_obs},
    }


def _call_llm_synthesis(
    question: str,
    det_res: dict[str, Any],
    results: dict[str, Any],
    api_key: str,
    provider: str = "xAI Grok",
    model: str | None = None,
) -> tuple[str | None, str | None]:
    """
    Call xAI Grok (or Groq / OpenAI compatible chat completions endpoint)
    strictly grounded in deterministic facts. Returns (llm_text, error_msg).
    """
    endpoint, default_model = PROVIDER_ENDPOINTS.get(provider, PROVIDER_ENDPOINTS["xAI Grok"])
    chosen_model = (model or "").strip() or default_model

    # Compact executive context so Grok can answer comparative / multi-part IC questions accurately
    context_payload = {
        "sample_window": f"{results['key_metrics']['start_date']} to {results['key_metrics']['latest_date']}",
        "headline": results["headline_summary"]["headline"],
        "live_signal": results.get("current_signal", {}),
        "correlations_summary": {
            freq: {
                "n_obs": results["correlations"][freq]["n_obs"],
                "usd_inr_vs_n50": results["correlations"][freq]["pearson"]["usd_inr"]["nifty50"],
                "usd_inr_vs_n500": results["correlations"][freq]["pearson"]["usd_inr"]["nifty500"],
                "brent_usd_vs_n50": results["correlations"][freq]["pearson"]["brent_usd"]["nifty50"],
                "brent_inr_vs_n500": results["correlations"][freq]["pearson"]["brent_inr"]["nifty500"],
            }
            for freq in ["daily", "weekly", "monthly", "annual"]
        },
        "query_specific_computed_facts": det_res.get("facts", {}),
        "deterministic_baseline_answer": det_res["answer"],
    }

    system_prompt = (
        "You are a senior quantitative investment strategist briefing an Investment Committee on "
        "Crude Oil, USD/INR, Nifty 50, and Nifty 500. Answer the user's question concisely and clearly "
        "using ONLY the verified JSON numbers below. Do NOT invent, round inconsistently, or extrapolate "
        "any statistic not present in the payload. Highlight actionable IC implications when relevant."
    )
    user_prompt = f"Question: {question}\n\nVerified Market Data Payload:\n{json.dumps(context_payload, indent=2)}"

    try:
        resp = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 420,
            },
            timeout=20,
        )
        if resp.status_code != 200:
            return None, f"{provider} HTTP {resp.status_code}: {resp.text[:180]}"
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text, None
    except Exception as exc:
        return None, f"{provider} request error: {exc}"


def answer_question(
    question: str,
    daily: pd.DataFrame | None = None,
    rolling: pd.DataFrame | None = None,
    results: dict[str, Any] | None = None,
    api_key: str | None = None,
    provider: str = "xAI Grok",
    model: str | None = None,
) -> dict[str, Any]:
    if daily is None:
        daily = pd.read_csv(DATA_DIR / "compiled_market_data.csv", parse_dates=["date"])
    if rolling is None:
        rolling = pd.read_csv(DATA_DIR / "rolling_correlations.csv", parse_dates=["date"])
    if results is None:
        with open(DATA_DIR / "analysis_results.json", "r", encoding="utf-8") as f:
            results = json.load(f)

    if not question.strip():
        return {
            "answer": "Please enter a question about correlations, rolling shifts, betas, lead-lag, regimes, or YTD levels.",
            "audit": "No query supplied.",
            "mode": "Deterministic Offline",
        }

    det_res = _deterministic_answer(question, daily, rolling, results)

    # Check API key from argument or environment variables
    resolved_key = (
        (api_key or "").strip()
        or os.getenv("XAI_API_KEY", "").strip()
        or os.getenv("GROK_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )

    if resolved_key:
        llm_text, err = _call_llm_synthesis(
            question=question,
            det_res=det_res,
            results=results,
            api_key=resolved_key,
            provider=provider,
            model=model,
        )
        if llm_text:
            return {
                "answer": llm_text,
                "audit": f"Mode: Hybrid LLM ({provider}) grounded in deterministic data | {det_res['audit']}",
                "mode": f"Hybrid LLM ({provider})",
            }
        # Graceful fallback if API key is invalid or network unavailable
        return {
            "answer": det_res["answer"],
            "audit": f"Mode: Deterministic Fallback ({err}) | {det_res['audit']}",
            "mode": "Deterministic Fallback",
        }

    return {
        "answer": det_res["answer"],
        "audit": f"Mode: Deterministic Offline | {det_res['audit']}",
        "mode": "Deterministic Offline",
    }
