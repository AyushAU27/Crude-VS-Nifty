"""
Crude, Rupee & Nifty Correlation Dashboard (Streamlit)
======================================================
Executive interactive dashboard for the Investment Committee styled with a
crisp White & Light-Emerald institutional palette, visual hierarchy (F-pattern,
BANs with explicit units/windows), purposeful status signaling, story tabs,
and interactive scenario simulation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.nlq_engine import answer_question

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"

st.set_page_config(
    page_title="Crude, Rupee & Nifty — IC Macro Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FAF8F2;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #E4F2EA;
        border-right: 1px solid #C6DFD1;
    }
    .headline-card {
        background: linear-gradient(135deg, #FFFDF7 0%, #E6F4EC 100%);
        border: 1px solid #B7DEC8;
        border-left: 6px solid #059669;
        border-radius: 12px;
        padding: 18px 22px;
        height: 100%;
        box-shadow: 0 4px 16px rgba(5, 150, 105, 0.08);
    }
    .headline-tag {
        color: #047857;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .headline-text {
        color: #0F172A;
        font-size: 1.12rem;
        font-weight: 600;
        line-height: 1.45;
    }
    .signal-card {
        background-color: #FFFDF8;
        border: 1px solid #CBE3D5;
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    }
    .signal-GREEN { border-left: 6px solid #10B981; }
    .signal-AMBER { border-left: 6px solid #D97706; }
    .signal-RED { border-left: 6px solid #DC2626; }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .badge-GREEN { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
    .badge-AMBER { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .badge-RED { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .kpi-card {
        background-color: #FFFDF8;
        border: 1px solid #CBE3D5;
        border-radius: 10px;
        padding: 13px 15px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { color: #475569; font-size: 0.78rem; font-weight: 600; }
    .kpi-value { color: #0F172A; font-size: 1.42rem; font-weight: 700; margin: 2px 0; }
    .kpi-sub { font-size: 0.78rem; font-weight: 600; }
    .pos { color: #059669; }
    .neg { color: #DC2626; }
    div[data-testid="stMetric"] {
        background-color: #FFFDF8;
        border: 1px solid #CBE3D5;
        border-radius: 10px;
        padding: 12px 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    /* Keep all graphs/plots/maps inside sleek dark panels on cream-emerald shell */
    div[data-testid="stPlotlyChart"] {
        background-color: #0B1120;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 8px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
    }
    /* Crisp dark buttons & dark legible inputs/placeholders on green-white background */
    div[data-testid="stDownloadButton"] > button,
    div[data-testid="stButton"] > button {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
        border: 1px solid #0F172A !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    div[data-testid="stDownloadButton"] > button:hover,
    div[data-testid="stButton"] > button:hover {
        background-color: #065F46 !important;
        border-color: #065F46 !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stDateInput"] input,
    div[data-testid="stSelectbox"] > div > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #475569 !important;
    }
    div[data-testid="stTextInput"] input::placeholder {
        color: #334155 !important;
        opacity: 1 !important;
    }
    .audit-box {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.82rem;
        color: #065F46;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown("**Created by:** AYUSH UPADHYAY · **Roll No:** E23CSEU1146")
@st.cache_data
def load_all_data():
    daily = pd.read_csv(DATA_DIR / "compiled_market_data.csv", parse_dates=["date"])
    weekly = pd.read_csv(DATA_DIR / "weekly_returns.csv", parse_dates=["date"])
    monthly = pd.read_csv(DATA_DIR / "monthly_returns.csv", parse_dates=["date"])
    annual = pd.read_csv(DATA_DIR / "annual_returns.csv", parse_dates=["date"])
    rolling = pd.read_csv(DATA_DIR / "rolling_correlations.csv", parse_dates=["date"])
    data_dict = pd.read_csv(DATA_DIR / "data_dictionary.csv")
    with open(DATA_DIR / "analysis_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(DATA_DIR / "cleaning_log.json", "r", encoding="utf-8") as f:
        cleaning = json.load(f)
    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "annual": annual,
        "rolling": rolling,
        "data_dict": data_dict,
        "results": results,
        "cleaning": cleaning,
    }


def style_dark_plot(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        font=dict(color="#E2E8F0"),
        title_font=dict(color="#F8FAFC", size=15),
        legend=dict(font=dict(color="#E2E8F0")),
        coloraxis_colorbar=dict(tickfont=dict(color="#E2E8F0"), title_font=dict(color="#E2E8F0")),
        height=height,
        margin=dict(l=14, r=14, t=48, b=14),
    )
    fig.update_xaxes(gridcolor="#1F2937", zerolinecolor="#475569", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0"))
    fig.update_yaxes(gridcolor="#1F2937", zerolinecolor="#475569", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0"))
    return fig


data = load_all_data()
daily = data["daily"]
rolling = data["rolling"]
results = data["results"]
cleaning = data["cleaning"]
km = results["key_metrics"]
sig = results["current_signal"]

# ------------------------------------------------------------------
# Sidebar Filters (Drill-down + Optional Grok LLM + CSV Download)
# ------------------------------------------------------------------
st.sidebar.title("Dashboard Controls")
st.sidebar.caption("Filters dynamically slice charts, matrices, and export.")

min_dt = daily["date"].min().date()
max_dt = daily["date"].max().date()
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_dt, max_dt),
    min_value=min_dt,
    max_value=max_dt,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_filter, end_filter = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_filter, end_filter = pd.Timestamp(min_dt), pd.Timestamp(max_dt)

freq_choice = st.sidebar.radio(
    "Return Frequency",
    options=["Daily", "Weekly", "Monthly", "Annual"],
    index=1,
    horizontal=True,
)
freq_key = freq_choice.lower()

crude_basis = st.sidebar.radio(
    "Crude Pricing Basis",
    options=["Brent (INR)", "Brent (USD)"],
    index=0,
    horizontal=True,
)
crude_col = "brent_inr" if crude_basis == "Brent (INR)" else "brent_usd"

roll_window = st.sidebar.radio(
    "Rolling Window",
    options=["60-Day", "180-Day"],
    index=0,
    horizontal=True,
)
roll_suffix = "60d" if roll_window == "60-Day" else "180d"

f_daily = daily[(daily["date"] >= start_filter) & (daily["date"] <= end_filter)].copy()
f_roll = rolling[(rolling["date"] >= start_filter) & (rolling["date"] <= end_filter)].copy()
freq_df_full = data[freq_key]
f_freq = freq_df_full[(freq_df_full["date"] >= start_filter) & (freq_df_full["date"] <= end_filter)].copy()

st.sidebar.markdown("---")
with st.sidebar.expander("AI / LLM Settings (Optional Grok API)"):
    llm_provider = st.selectbox("Provider", ["xAI Grok", "Groq", "OpenAI"], index=0)
    default_mod = "grok-3-mini" if llm_provider == "xAI Grok" else ("llama-3.3-70b-versatile" if llm_provider == "Groq" else "gpt-4o-mini")
    llm_model = st.text_input("Model", value=default_mod)
    llm_api_key = st.text_input("API Key (optional)", type="password", help="Leave blank for 100% offline deterministic mode.")

st.sidebar.markdown("---")
st.sidebar.write(f"Aligned NSE Days: **{len(f_daily):,}**")
st.sidebar.write(f"{freq_choice} Periods: **{len(f_freq):,}**")
st.sidebar.write(f"Last Refresh: **{km['latest_date']}**")
st.sidebar.download_button(
    label="Download Filtered CSV",
    data=f_daily.to_csv(index=False).encode("utf-8"),
    file_name=f"crude_rupee_nifty_{start_filter.strftime('%Y%m%d')}_{end_filter.strftime('%Y%m%d')}.csv",
    mime="text/csv",
)

# ------------------------------------------------------------------
# 1. TOP ROW: HEADLINE INSIGHT + LIVE IC HEDGE STATUS
# ------------------------------------------------------------------
top_l, top_r = st.columns([2.15, 1.0])
with top_l:
    st.markdown(
        f"""
        <div class="headline-card">
          <div class="headline-tag">Investment Committee Headline Insight · {km['start_date']} to {km['latest_date']}</div>
          <div class="headline-text">{results['headline_summary']['headline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_r:
    st.markdown(
        f"""
        <div class="signal-card signal-{sig['level']}">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="font-size:0.76rem; font-weight:700; color:#475569; text-transform:uppercase;">Live IC Hedge Signal ({sig['as_of_date']})</span>
            <span class="badge badge-{sig['level']}">{sig['status']}</span>
          </div>
          <div style="font-size:0.84rem; color:#1E293B; margin-bottom:6px;">{sig['rationale']}</div>
          <div style="font-size:0.78rem; color:#475569;">
            20D USD/INR: <b>{sig['fx_20d_pct']:+.2f}%</b> · VIX: <b>{sig['india_vix']:.2f}</b> · 20D Brent(INR): <b>{sig['brent_inr_20d_pct']:+.2f}%</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ------------------------------------------------------------------
# 2. BANs (BIG AGGREGATE NUMBERS WITH UNITS & TIME WINDOWS)
# ------------------------------------------------------------------
kpi_cols = st.columns(5)
units = {
    "brent_usd": "$/bbl",
    "usd_inr": "₹/$",
    "brent_inr": "₹/bbl",
    "nifty50": "pts",
    "nifty500": "pts",
}
for col_ui, key in zip(kpi_cols, ["brent_usd", "usd_inr", "brent_inr", "nifty50", "nifty500"]):
    s = km["series"][key]
    ytd_cls = "pos" if s["ytd_pct"] >= 0 else "neg"
    prefix = "₹" if key == "brent_inr" else ("$" if key == "brent_usd" else "")
    col_ui.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{s['label']} ({units[key]} · {km['latest_date']})</div>
          <div class="kpi-value">{prefix}{s['latest_level']:,.2f}</div>
          <div class="kpi-sub {ytd_cls}">YTD (vs {km['ytd_base_date'][:4]}): {s['ytd_pct']:+.2f}% · 10Y CAGR: {s['cagr_pct']:+.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
pair_stats = results["rolling"]["pair_stats"]
sens_sel = results["sensitivities"]["weekly" if freq_key == "annual" else freq_key]
c1, c2, c3, c4 = st.columns(4)

p_crude_500 = pair_stats[f"{crude_col}__vs__nifty500"]
p_fx_50 = pair_stats["usd_inr__vs__nifty50"]
beta_50_crude = sens_sel["nifty50"][f"vs_{crude_col}"]["params"][f"{crude_col}_ret"]
beta_500_crude = sens_sel["nifty500"][f"vs_{crude_col}"]["params"][f"{crude_col}_ret"]
beta_50_fx = sens_sel["nifty50"]["vs_usd_inr"]["params"]["usd_inr_ret"]
beta_500_fx = sens_sel["nifty500"]["vs_usd_inr"]["params"]["usd_inr_ret"]

c1.metric(
    f"Current 60D Corr ({crude_basis} vs Nifty 500)",
    f"{p_crude_500['latest_60d']:+.3f}",
    delta=f"{p_crude_500['latest_60d'] - p_crude_500['mean_60d']:+.3f} vs 10Y avg ({p_crude_500['mean_60d']:+.3f})",
)
c2.metric(
    "Current 60D Corr (USD/INR vs Nifty 50)",
    f"{p_fx_50['latest_60d']:+.3f}",
    delta=f"{p_fx_50['latest_60d'] - p_fx_50['mean_60d']:+.3f} vs 10Y avg ({p_fx_50['mean_60d']:+.3f})",
)
c3.metric(
    f"Nifty 500 / 50 Beta to {crude_basis}",
    f"{beta_500_crude:+.3f} / {beta_50_crude:+.3f}",
    delta=f"{freq_choice if freq_key != 'annual' else 'Weekly'} OLS (HAC)",
    delta_color="off",
)
c4.metric(
    "Nifty 500 / 50 Beta to USD/INR",
    f"{beta_500_fx:+.3f} / {beta_50_fx:+.3f}",
    delta=f"{freq_choice if freq_key != 'annual' else 'Weekly'} OLS (HAC)",
    delta_color="off",
)

# ------------------------------------------------------------------
# 3. STORY-FLOW TABS
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Co-Movement & Trends",
    "2. Rolling Shocks & Beta Drift",
    "3. Lead-Lag & Regression Fit",
    "4. Regimes, What-If Simulator & AI Q&A",
])

with tab1:
    col_l, col_r = st.columns([1.0, 1.25])
    with col_l:
        corr_method = st.radio("Correlation Method", ["Pearson", "Spearman"], horizontal=True)
        ret_cols = ["brent_usd_ret", "usd_inr_ret", "brent_inr_ret", "nifty50_ret", "nifty500_ret"]
        labels = ["Brent (USD)", "USD/INR", "Brent (INR)", "Nifty 50", "Nifty 500"]
        corr_df = f_freq[ret_cols].dropna().corr(method=corr_method.lower())
        corr_df.index = labels
        corr_df.columns = labels
        fig_hm = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"{freq_choice} Return Correlation ({corr_method}, N={len(f_freq[ret_cols].dropna())})",
        )
        style_dark_plot(fig_hm, height=390)
        st.plotly_chart(fig_hm, use_container_width=True, theme=None)

    with col_r:
        norm_df = f_daily[["date", crude_col, "usd_inr", "nifty50", "nifty500"]].copy()
        for col in [crude_col, "usd_inr", "nifty50", "nifty500"]:
            norm_df[col] = norm_df[col] / norm_df[col].iloc[0] * 100.0
        fig_norm = go.Figure()
        fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["nifty500"], name="Nifty 500", line=dict(color="#38BDF8", width=2.4)))
        fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["nifty50"], name="Nifty 50", line=dict(color="#818CF8", width=1.8, dash="dot")))
        fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df[crude_col], name=crude_basis, line=dict(color="#F59E0B", width=1.9)))
        fig_norm.add_trace(go.Scatter(x=norm_df["date"], y=norm_df["usd_inr"], name="USD/INR", line=dict(color="#F43F5E", width=1.8)))
        fig_norm.update_layout(
            title="Indexed Trajectory (Base = 100 at Selected Start Date)",
            legend=dict(orientation="h", y=1.08),
            yaxis_title="Index (Start = 100)",
            hovermode="x unified",
        )
        style_dark_plot(fig_norm, height=425)
        st.plotly_chart(fig_norm, use_container_width=True, theme=None)

    st.subheader("10-Year Equity Tail Risk & Drawdown Comparison (Nifty 50 vs Nifty 500)")
    tr_data = results["spread_and_tail_risk"]["tail_risk"]
    tr_df = pd.DataFrame([
        {"Index": "Nifty 50", **tr_data["nifty50"]},
        {"Index": "Nifty 500", **tr_data["nifty500"]},
    ])
    st.dataframe(tr_df, use_container_width=True, hide_index=True)

with tab2:
    fig_roll = go.Figure()
    for col, name, color, width in [
        (f"{crude_col}__vs__nifty500_{roll_suffix}", f"{crude_basis} vs Nifty 500", "#38BDF8", 2.3),
        (f"{crude_col}__vs__nifty50_{roll_suffix}", f"{crude_basis} vs Nifty 50", "#818CF8", 1.7),
        (f"usd_inr__vs__nifty50_{roll_suffix}", "USD/INR vs Nifty 50", "#F43F5E", 2.0),
    ]:
        fig_roll.add_trace(go.Scatter(x=f_roll["date"], y=f_roll[col], name=name, line=dict(color=color, width=width)))
    fig_roll.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1)

    events = [ev for ev in results["rolling"]["macro_events"] if start_filter <= pd.Timestamp(ev["date"]) <= end_filter]
    for idx_ev, ev in enumerate(events):
        fig_roll.add_vline(x=ev["date"], line_dash="dot", line_color="#FBBF24", line_width=1.2, opacity=0.75)
        fig_roll.add_annotation(
            x=ev["date"], y=0.92 if idx_ev % 2 == 0 else -0.88,
            text=ev["title"].split("&")[0].strip()[:20], showarrow=False,
            font=dict(size=10, color="#FDE68A"), bgcolor="rgba(15,23,42,0.85)",
        )
    fig_roll.update_layout(
        title=f"{roll_window} Rolling Correlations Over Time (with Verified Macro Shock Markers)",
        yaxis=dict(range=[-1.0, 1.0], title="Rolling Correlation"),
        legend=dict(orientation="h", y=1.08),
        hovermode="x unified",
    )
    style_dark_plot(fig_roll, height=410)
    st.plotly_chart(fig_roll, use_container_width=True, theme=None)

    fig_beta = go.Figure()
    fig_beta.add_trace(go.Scatter(x=f_roll["date"], y=f_roll["beta_60d_n500_usd_inr"], name="Nifty 500 Beta to USD/INR (60D)", line=dict(color="#F43F5E", width=2.0)))
    fig_beta.add_trace(go.Scatter(x=f_roll["date"], y=f_roll["beta_60d_n500_brent_inr"], name="Nifty 500 Beta to Brent INR (60D)", line=dict(color="#38BDF8", width=1.8)))
    fig_beta.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1)
    fig_beta.update_layout(
        title="Time-Varying Hedge Ratio: 60-Day Rolling Equity Betas",
        yaxis_title="Rolling 60D Beta",
        legend=dict(orientation="h", y=1.12),
        hovermode="x unified",
    )
    style_dark_plot(fig_beta, height=290)
    st.plotly_chart(fig_beta, use_container_width=True, theme=None)

    with st.expander("View Macro Event Timeline & Statistical Z-Score Anomalies"):
        st.dataframe(pd.DataFrame(results["rolling"]["macro_events"]), use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame(results["rolling"]["anomalies"]), use_container_width=True, hide_index=True)

with tab3:
    col_ll, col_sc = st.columns([1.0, 1.15])
    with col_ll:
        ll_pair = st.selectbox(
            "Lead-Lag Pair (Lag +k: Macro precedes Equity by k days)",
            options=[f"{crude_col}__vs__nifty500", f"{crude_col}__vs__nifty50", "usd_inr__vs__nifty500", "usd_inr__vs__nifty50"],
            format_func=lambda s: s.replace("__vs__", " → ").replace("_", " ").upper(),
        )
        ll_data = pd.DataFrame(results["lead_lag"]["daily_lags"][ll_pair])
        colors_ll = ["#38BDF8" if l == 0 else ("#F59E0B" if l > 0 else "#64748B") for l in ll_data["lag"]]
        fig_ll = go.Figure(go.Bar(x=ll_data["lag"], y=ll_data["corr"], marker_color=colors_ll))
        fig_ll.update_layout(
            title="Cross-Correlation (-20 to +20 Trading Days)",
            xaxis_title="Lag k (Days)",
            yaxis_title="Correlation",
        )
        style_dark_plot(fig_ll, height=350)
        st.plotly_chart(fig_ll, use_container_width=True, theme=None)
        gr = results["lead_lag"]["granger_causality"][ll_pair]
        st.info(f"**Granger Causality (Lags 1–5):** min p = **{gr['x_causes_y_min_p']:.5f}** ({gr['x_causes_y_best_lag']}); reverse p = **{gr['y_causes_x_min_p']:.5f}** → Bidirectional global risk-appetite feedback + timezone sequencing.")

    with col_sc:
        c_sc1, c_sc2 = st.columns([1.2, 1.0])
        scatter_x = c_sc1.radio("Scatter X-Axis (Weekly)", ["USD/INR Return (%)", f"{crude_basis} Return (%)"], horizontal=True)
        scatter_color = c_sc2.radio("Color By", ["Year (2016–2026)", "Train vs OOS"], horizontal=True)
        w_df = data["weekly"].copy()
        w_df = w_df[(w_df["date"] >= start_filter) & (w_df["date"] <= end_filter)].dropna(subset=["nifty500_ret", "usd_inr_ret", f"{crude_col}_ret"])
        x_field = "usd_inr_ret" if scatter_x.startswith("USD/INR") else f"{crude_col}_ret"
        color_vals = w_df["date"].dt.year.astype(str) if scatter_color.startswith("Year") else np.where(w_df["date"] >= "2024-01-01", "2024–2026 (OOS)", "2016–2023 (Train)")
        color_label = "Year" if scatter_color.startswith("Year") else "Period"
        w_plot = pd.DataFrame({
            "Macro Return (%)": w_df[x_field] * 100.0,
            "Nifty 500 Return (%)": w_df["nifty500_ret"] * 100.0,
            color_label: color_vals,
        })
        fig_sc = px.scatter(
            w_plot,
            x="Macro Return (%)",
            y="Nifty 500 Return (%)",
            color=color_label,
            title=f"Weekly Return Relationship: {scatter_x} vs Nifty 500",
            opacity=0.78,
        )
        slope, intercept = np.polyfit(w_plot["Macro Return (%)"], w_plot["Nifty 500 Return (%)"], 1)
        x_line = np.linspace(w_plot["Macro Return (%)"].min(), w_plot["Macro Return (%)"].max(), 50)
        fig_sc.add_trace(go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name=f"OLS Slope (β={slope:.2f})", line=dict(color="#F8FAFC", width=2.5)))
        style_dark_plot(fig_sc, height=415)
        st.plotly_chart(fig_sc, use_container_width=True, theme=None)

    sm = results["sensitivities"]["monthly"]
    comp_df = pd.DataFrame([
        {"Index": "Nifty 50", "Signal": "Brent (USD)", "Monthly R² (%)": sm["nifty50"]["vs_brent_usd"]["r2"] * 100},
        {"Index": "Nifty 500", "Signal": "Brent (USD)", "Monthly R² (%)": sm["nifty500"]["vs_brent_usd"]["r2"] * 100},
        {"Index": "Nifty 50", "Signal": "Brent (INR) Product", "Monthly R² (%)": sm["nifty50"]["vs_brent_inr"]["r2"] * 100},
        {"Index": "Nifty 500", "Signal": "Brent (INR) Product", "Monthly R² (%)": sm["nifty500"]["vs_brent_inr"]["r2"] * 100},
        {"Index": "Nifty 50", "Signal": "USD/INR Only", "Monthly R² (%)": sm["nifty50"]["vs_usd_inr"]["r2"] * 100},
        {"Index": "Nifty 500", "Signal": "USD/INR Only", "Monthly R² (%)": sm["nifty500"]["vs_usd_inr"]["r2"] * 100},
        {"Index": "Nifty 50", "Signal": "Two-Factor (Brent + FX)", "Monthly R² (%)": sm["nifty50"]["two_factor_usd_fx"]["r2"] * 100},
        {"Index": "Nifty 500", "Signal": "Two-Factor (Brent + FX)", "Monthly R² (%)": sm["nifty500"]["two_factor_usd_fx"]["r2"] * 100},
    ])
    fig_r2 = px.bar(
        comp_df,
        x="Signal",
        y="Monthly R² (%)",
        color="Index",
        barmode="group",
        text_auto=".1f",
        color_discrete_sequence=["#818CF8", "#38BDF8"],
        title="Why Two-Factor Decomposition Beats Naive Product (Monthly R² %)",
    )
    style_dark_plot(fig_r2, height=270)
    st.plotly_chart(fig_r2, use_container_width=True, theme=None)

with tab4:
    c_reg, c_sim = st.columns([1.2, 1.0])
    with c_reg:
        st.subheader("Regime Analysis & Out-of-Sample Hedge Validation")
        reg_tab = st.radio("Regime Dimension", ["VIX Regimes", "Rupee Regimes", "Crude Regimes", "Out-of-Sample Rules"], horizontal=True)
        reg = results["regimes"]
        if reg_tab == "VIX Regimes":
            rdf = pd.DataFrame(reg["vix_regimes"])
            st.dataframe(rdf[["regime", "pct_of_sample", "nifty50_ann_ret_pct", "nifty500_ann_ret_pct", "nifty500_ann_vol_pct", "beta_n500_usd_inr", "corr_usd_inr_n500"]], use_container_width=True, hide_index=True)
        elif reg_tab == "Rupee Regimes":
            rdf = pd.DataFrame(reg["rupee_regimes"])
            st.dataframe(rdf[["regime", "pct_of_sample", "nifty50_ann_ret_pct", "nifty500_ann_ret_pct", "corr_usd_inr_n50", "corr_usd_inr_n500", "beta_n500_usd_inr"]], use_container_width=True, hide_index=True)
        elif reg_tab == "Crude Regimes":
            rdf = pd.DataFrame(reg["crude_regimes"])
            st.dataframe(rdf[["regime", "pct_of_sample", "nifty50_ann_ret_pct", "nifty500_ann_ret_pct", "corr_brent_usd_n50", "corr_brent_inr_n50", "beta_n500_brent_inr"]], use_container_width=True, hide_index=True)
        else:
            oos = results["out_of_sample"]
            st.dataframe(pd.DataFrame([oos["train_2016_2023"], oos["test_2024_latest"], oos["fx_vix_train"], oos["fx_vix_test"]]), use_container_width=True, hide_index=True)

    with c_sim:
        st.subheader("Interactive What-If Macro Shock Simulator (1-Month Horizon)")
        st.caption("Estimates Nifty 50 vs Nifty 500 impact from historical Two-Factor & VIX-Regime betas.")
        sim_brent = st.slider("Brent (USD) 1-Month Shock (%)", -25.0, 35.0, 15.0, 1.0)
        sim_fx = st.slider("USD/INR 1-Month Move (% ; +ve = Rupee Weakens)", -4.0, 6.0, 2.0, 0.25)
        sim_vix_regime = st.radio("Volatility Regime", ["Normal VIX (< 18.1)", "High VIX (>= 18.1)"], horizontal=True)

        m50 = sm["nifty50"]["two_factor_usd_fx"]["params"]
        m500 = sm["nifty500"]["two_factor_usd_fx"]["params"]
        vix_mult = 1.0 if sim_vix_regime.startswith("Normal") else abs(reg["vix_regimes"][0]["beta_n500_usd_inr"] / reg["vix_regimes"][1]["beta_n500_usd_inr"])

        est_50 = m50["brent_usd_ret"] * sim_brent + (m50["usd_inr_ret"] * vix_mult) * sim_fx
        est_500 = m500["brent_usd_ret"] * sim_brent + (m500["usd_inr_ret"] * vix_mult) * sim_fx

        s1, s2 = st.columns(2)
        s1.metric("Est. Nifty 50 Shock Impact", f"{est_50:+.2f}%", delta=f"VIX Mult: {vix_mult:.2f}x", delta_color="off")
        s2.metric("Est. Nifty 500 Shock Impact", f"{est_500:+.2f}%", delta=f"Spread (500-50): {est_500 - est_50:+.2f}%", delta_color="off")

    st.markdown("---")
    col_nlq, col_ic = st.columns([1.15, 1.0])
    with col_nlq:
        st.subheader("AI-Assisted Natural Language Question Box (Audit-Verified)")
        presets = [
            "What was the 60-day correlation between crude and Nifty 500 in March 2022?",
            "Is crude priced in INR a better signal than crude in USD?",
            "Does crude or USD/INR lead Nifty returns?",
            "How does the relationship change in high volatility regimes?",
            "What is the out-of-sample test result?",
        ]
        preset_choice = st.selectbox("Sample IC Questions:", ["Custom question..."] + presets)
        user_q = st.text_input("Ask about any month, correlation, beta, or regime:", value="" if preset_choice == "Custom question..." else preset_choice)
        if user_q.strip():
            res_nlq = answer_question(
                user_q,
                daily=daily,
                rolling=rolling,
                results=results,
                api_key=llm_api_key,
                provider=llm_provider,
                model=llm_model,
            )
            st.caption(f"Engine: **{res_nlq['mode']}**")
            st.markdown(res_nlq["answer"])
            st.markdown(f"<div class='audit-box'><b>Audit Verification Trail:</b> {res_nlq['audit']}</div>", unsafe_allow_html=True)

    with col_ic:
        st.subheader("IC Decision Playbook")
        st.markdown(
            """
            1. **Do NOT hedge on Brent USD headlines alone:** Unconditional correlation averages near zero as demand crashes (`+0.70` Mar 2020) and supply shocks (`-0.58` Jun 2026) cancel out.
            2. **Monitor USD/INR + India VIX:** Currency depreciation drives `-0.52` monthly (`-0.82` annual) correlation; in High-VIX regimes, FX beta more than doubles (`-0.23 → -0.56`).
            3. **Action Rule:** Deploy Nifty 500 protective puts / large-cap tilt only when `20D USD/INR > +1.0%` AND `India VIX >= 18` (validated out-of-sample on `2024–2026`).
            """
        )

with st.expander("Data Notes, Cleaning Log, Sources & Data Dictionary"):
    am = cleaning["alignment_meta"]
    st.markdown(
        f"""
        - **Sources:** Yahoo Finance public feeds (`BZ=F`, `INR=X`, `^NSEI`, `^CRSLDX`, `^INDIAVIX`).
        - **Sample Period:** `{km['start_date']}` to `{km['latest_date']}` (**{cleaning['row_counts']['daily']:,}** NSE trading days, **{cleaning['row_counts']['weekly']}** weeks, **{cleaning['row_counts']['monthly']}** months, **{cleaning['row_counts']['annual']}** annual periods).
        - **Price Return vs Total Return (TRI):** Daily public feeds are Price Return indices; short-horizon return correlations and betas are invariant to ~1.2–1.5% annual dividend yield.
        - **Holiday Alignment:** Anchored to NSE trading calendar (Brent forward-filled on {am['nse_days_brent_ffilled']} US/UK holidays; USD/INR on {am['nse_days_usd_inr_ffilled']} days; strict inner-join diff `< 0.005`).
        """
    )
    st.dataframe(data["data_dict"], use_container_width=True, hide_index=True)
