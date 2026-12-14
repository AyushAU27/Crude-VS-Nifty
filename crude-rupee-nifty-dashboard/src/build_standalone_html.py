"""
Standalone Interactive HTML Dashboard Builder
===========================================
Generates `outputs/Crude_Rupee_Nifty_Dashboard.html` — a self-contained,
single-file interactive dashboard using Plotly.js featuring:
  - Headline Insight + Live IC Hedge Signal Status Card
  - BAN KPI Cards (with units & time windows) + Correlation/Beta Strip
  - Interactive Story Tabs (plus All-Sections mode)
  - Correlation Heatmap (Daily/Weekly/Monthly/Annual + Pearson/Spearman)
  - 10Y Rolling Correlation + 60D Rolling Equity Beta Drift
  - Lead-Lag Cross-Correlation + Weekly Regression Scatter Plot
  - Volatility/Out-of-Sample Regimes + Tail-Risk Table + What-If Shock Simulator
  - Audit-Verified NLQ Box + Filtered CSV Export
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "analysis_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(DATA_DIR / "cleaning_log.json", "r", encoding="utf-8") as f:
        cleaning = json.load(f)

    daily = pd.read_csv(DATA_DIR / "compiled_market_data.csv")
    weekly = pd.read_csv(DATA_DIR / "weekly_returns.csv").dropna(subset=["nifty500_ret", "usd_inr_ret", "brent_inr_ret", "brent_usd_ret"])
    rolling = pd.read_csv(DATA_DIR / "rolling_correlations.csv")
    data_dict = pd.read_csv(DATA_DIR / "data_dictionary.csv")

    roll_payload = {
        "dates": rolling["date"].tolist(),
        "brent_inr__vs__nifty500_60d": rolling["brent_inr__vs__nifty500_60d"].round(4).where(rolling["brent_inr__vs__nifty500_60d"].notna(), None).tolist(),
        "brent_inr__vs__nifty50_60d": rolling["brent_inr__vs__nifty50_60d"].round(4).where(rolling["brent_inr__vs__nifty50_60d"].notna(), None).tolist(),
        "brent_usd__vs__nifty500_60d": rolling["brent_usd__vs__nifty500_60d"].round(4).where(rolling["brent_usd__vs__nifty500_60d"].notna(), None).tolist(),
        "brent_usd__vs__nifty50_60d": rolling["brent_usd__vs__nifty50_60d"].round(4).where(rolling["brent_usd__vs__nifty50_60d"].notna(), None).tolist(),
        "usd_inr__vs__nifty50_60d": rolling["usd_inr__vs__nifty50_60d"].round(4).where(rolling["usd_inr__vs__nifty50_60d"].notna(), None).tolist(),
        "brent_inr__vs__nifty500_180d": rolling["brent_inr__vs__nifty500_180d"].round(4).where(rolling["brent_inr__vs__nifty500_180d"].notna(), None).tolist(),
        "brent_inr__vs__nifty50_180d": rolling["brent_inr__vs__nifty50_180d"].round(4).where(rolling["brent_inr__vs__nifty50_180d"].notna(), None).tolist(),
        "brent_usd__vs__nifty500_180d": rolling["brent_usd__vs__nifty500_180d"].round(4).where(rolling["brent_usd__vs__nifty500_180d"].notna(), None).tolist(),
        "brent_usd__vs__nifty50_180d": rolling["brent_usd__vs__nifty50_180d"].round(4).where(rolling["brent_usd__vs__nifty50_180d"].notna(), None).tolist(),
        "usd_inr__vs__nifty50_180d": rolling["usd_inr__vs__nifty50_180d"].round(4).where(rolling["usd_inr__vs__nifty50_180d"].notna(), None).tolist(),
        "beta_60d_n500_usd_inr": rolling["beta_60d_n500_usd_inr"].round(3).where(rolling["beta_60d_n500_usd_inr"].notna(), None).tolist(),
        "beta_60d_n500_brent_inr": rolling["beta_60d_n500_brent_inr"].round(3).where(rolling["beta_60d_n500_brent_inr"].notna(), None).tolist(),
    }

    weekly_scatter = {
        "dates": weekly["date"].tolist(),
        "usd_inr_pct": (weekly["usd_inr_ret"] * 100.0).round(3).tolist(),
        "brent_inr_pct": (weekly["brent_inr_ret"] * 100.0).round(3).tolist(),
        "brent_usd_pct": (weekly["brent_usd_ret"] * 100.0).round(3).tolist(),
        "nifty500_pct": (weekly["nifty500_ret"] * 100.0).round(3).tolist(),
    }

    rolling["ym"] = rolling["date"].str.slice(0, 7)
    monthly_snap = (
        rolling.groupby("ym")
        .agg(
            brent_inr_n500_60d=("brent_inr__vs__nifty500_60d", "mean"),
            brent_inr_n500_end=("brent_inr__vs__nifty500_60d", "last"),
            brent_usd_n50_60d=("brent_usd__vs__nifty50_60d", "mean"),
            usd_inr_n50_60d=("usd_inr__vs__nifty50_60d", "mean"),
            n_days=("date", "count"),
        )
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    payload = {
        "results": results,
        "cleaning": cleaning,
        "rolling": roll_payload,
        "weekly_scatter": weekly_scatter,
        "monthly_snap": monthly_snap,
        "data_dict": data_dict.to_dict(orient="records"),
        "daily_sample_count": int(len(daily)),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Crude, Rupee & Nifty — Investment Committee Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  :root {{
    --bg: #faf8f2; --panel: #fffdf8; --panel-2: #e4f2ea; --border: #cbe3d5;
    --text: #0f172a; --muted: #475569; --accent: #059669; --accent-2: #0d9488;
    --green: #059669; --red: #dc2626; --amber: #d97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 22px 20px 60px; }}
  .top-row {{ display: grid; grid-template-columns: 2.15fr 1fr; gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 960px) {{ .top-row {{ grid-template-columns: 1fr; }} }}
  .headline-card {{
    background: linear-gradient(135deg, #fffdf7 0%, #e6f4ec 100%);
    border: 1px solid #b7dec8; border-left: 6px solid var(--accent); border-radius: 12px; padding: 18px 22px;
    box-shadow: 0 4px 16px rgba(5, 150, 105, 0.08);
  }}
  .headline-tag {{ color: #047857; font-size: 11.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }}
  .headline-text {{ font-size: 18px; font-weight: 600; color: #0f172a; line-height: 1.45; }}
  .signal-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  }}
  .signal-GREEN {{ border-left: 6px solid #10b981; }}
  .signal-AMBER {{ border-left: 6px solid #d97706; }}
  .signal-RED {{ border-left: 6px solid #dc2626; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge-GREEN {{ background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }}
  .badge-AMBER {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .badge-RED {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 12px; background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px; margin-bottom: 16px; align-items: center; justify-content: space-between;
    box-shadow: 0 2px 8px rgba(15,23,42,0.03);
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ctrl-label {{ font-size: 11.5px; font-weight: 700; color: #065f46; text-transform: uppercase; }}
  select, button.tab-btn, input.nlq-input {{
    background: #fffdf8; color: #0f172a; border: 1px solid #475569;
    border-radius: 7px; padding: 6px 11px; font-size: 12.5px; cursor: pointer;
  }}
  input.nlq-input::placeholder {{ color: #334155; opacity: 1; }}
  button.tab-btn.active {{ background: #0f172a; color: #ffffff; border-color: #0f172a; font-weight: 700; }}
  .story-tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
  .story-btn {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  .story-btn.active {{ background: #e4f2ea; color: #065f46; border-color: var(--accent); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .kpi-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px; box-shadow: 0 2px 8px rgba(15,23,42,0.03); }}
  .kpi-label {{ color: var(--muted); font-size: 11.5px; font-weight: 600; }}
  .kpi-val {{ color: #0f172a; font-size: 22px; font-weight: 700; margin: 2px 0; }}
  .kpi-sub {{ font-size: 11.5px; font-weight: 600; }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 960px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 2px 10px rgba(15,23,42,0.03); }}
  .dark-plot-wrap {{ background: #0b1120; border-radius: 10px; padding: 8px; border: 1px solid #1e293b; }}
  h2 {{ font-size: 15.5px; margin: 0 0 10px; color: #0f172a; font-weight: 700; }}
  .sub-note {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }}
  th, td {{ border-bottom: 1px solid #e2efe8; padding: 7px 10px; text-align: left; }}
  th {{ color: #065f46; font-weight: 600; background: #e4f2ea; }}
  .nlq-row {{ display: flex; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
  input.nlq-input {{ flex: 1; min-width: 240px; cursor: text; }}
  .nlq-answer {{ background: #faf8f2; border-left: 3px solid var(--green); padding: 12px 14px; border-radius: 8px; font-size: 13px; margin-top: 8px; }}
  .audit-box {{ margin-top: 8px; font-size: 11.5px; color: #065f46; border-top: 1px solid #cbe3d5; padding-top: 6px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .pill {{ background: #e4f2ea; border: 1px solid #a7f3d0; color: #065f46; border-radius: 999px; padding: 4px 10px; font-size: 11.5px; cursor: pointer; }}
  .pill:hover {{ border-color: var(--accent); background: #d1fae5; }}
  .hidden {{ display: none; }}
  .sim-box {{ background: #f6f3e8; border: 1px solid #cbe3d5; border-radius: 10px; padding: 14px; }}
  .sim-out {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }}
  .sim-metric {{ background: #fffdf8; border: 1px solid #cbe3d5; border-radius: 8px; padding: 10px 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="top-row">
    <div class="headline-card">
      <div class="headline-tag" id="headline-tag">Investment Committee Headline Insight</div>
      <div class="headline-text" id="headline-text"></div>
    </div>
    <div class="signal-card" id="signal-card"></div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <span class="ctrl-label">Frequency:</span>
      <button class="tab-btn" onclick="setFreq('daily', this)">Daily</button>
      <button class="tab-btn active" onclick="setFreq('weekly', this)">Weekly</button>
      <button class="tab-btn" onclick="setFreq('monthly', this)">Monthly</button>
      <button class="tab-btn" onclick="setFreq('annual', this)">Annual</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Crude Basis:</span>
      <button class="tab-btn active" onclick="setCrude('brent_inr', this)">Brent (INR)</button>
      <button class="tab-btn" onclick="setCrude('brent_usd', this)">Brent (USD)</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Rolling:</span>
      <button class="tab-btn active" onclick="setWindow('60d', this)">60-Day</button>
      <button class="tab-btn" onclick="setWindow('180d', this)">180-Day</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Date Focus:</span>
      <select id="date-focus" onchange="renderRolling(); renderScatter();">
        <option value="all">Full 10+ Years (2016–Latest)</option>
        <option value="2020-01-01">2020–Latest (COVID & Post-COVID)</option>
        <option value="2022-01-01">2022–Latest (War & Tightening)</option>
        <option value="2024-01-01">2024–Latest (Out-of-Sample Era)</option>
      </select>
      <button class="tab-btn" onclick="exportSummaryCSV()">Export Stats CSV</button>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>
  <div class="kpi-grid" id="corr-beta-grid" style="grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));"></div>

  <div class="story-tabs">
    <button class="story-btn active" onclick="setStoryTab('all', this)">All Sections (Full View)</button>
    <button class="story-btn" onclick="setStoryTab('sec-1', this)">1. Co-Movement &amp; Tail Risk</button>
    <button class="story-btn" onclick="setStoryTab('sec-2', this)">2. Rolling Shocks &amp; Beta Drift</button>
    <button class="story-btn" onclick="setStoryTab('sec-3', this)">3. Lead-Lag &amp; Regression Fit</button>
    <button class="story-btn" onclick="setStoryTab('sec-4', this)">4. Regimes, What-If Simulator &amp; AI Q&amp;A</button>
  </div>

  <!-- SECTION 1 -->
  <div id="sec-1" class="story-sec">
    <div class="grid-2">
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <h2 id="hm-title" style="margin:0;">Return Correlation Heatmap (Weekly)</h2>
          <div class="ctrl-group">
            <button class="tab-btn active" onclick="setCorrMethod('pearson', this)">Pearson</button>
            <button class="tab-btn" onclick="setCorrMethod('spearman', this)">Spearman</button>
          </div>
        </div>
        <div id="heatmap-chart" style="height: 360px;"></div>
        <div class="sub-note" id="hm-note"></div>
      </div>
      <div class="card">
        <h2>10-Year Tail Risk &amp; Drawdown Comparison (Nifty 50 vs Nifty 500)</h2>
        <div id="tail-table"></div>
        <h2 style="margin-top:16px;">Signal Explanatory Power: Monthly R² (Single vs Two-Factor)</h2>
        <div id="r2-chart" style="height: 245px;"></div>
      </div>
    </div>
  </div>

  <!-- SECTION 2 -->
  <div id="sec-2" class="story-sec">
    <div class="card">
      <h2 id="roll-title">60-Day Rolling Correlations Over Time (with Verified Macro Events)</h2>
      <div id="rolling-chart" style="height: 400px;"></div>
      <h2 style="margin-top:14px;">Time-Varying Hedge Ratio: 60-Day Rolling Equity Betas (Nifty 500)</h2>
      <div id="beta-chart" style="height: 260px;"></div>
      <div class="sub-note">Vertical amber lines indicate major macro shocks snapped to exact NSE trading dates.</div>
    </div>
  </div>

  <!-- SECTION 3 -->
  <div id="sec-3" class="story-sec">
    <div class="grid-2">
      <div class="card">
        <h2 id="ll-title">Lead-Lag Cross-Correlation (-20 to +20 Trading Days)</h2>
        <div id="leadlag-chart" style="height: 350px;"></div>
        <div class="sub-note" id="granger-note"></div>
      </div>
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <h2 style="margin:0;">Weekly Return Scatter &amp; OLS Fit vs Nifty 500</h2>
          <div class="ctrl-group">
            <button class="tab-btn active" onclick="setScatterX('usd_inr_pct', this)">USD/INR</button>
            <button class="tab-btn" onclick="setScatterX('brent_inr_pct', this)">Brent (INR)</button>
          </div>
        </div>
        <div id="scatter-chart" style="height: 350px;"></div>
      </div>
    </div>
  </div>

  <!-- SECTION 4 -->
  <div id="sec-4" class="story-sec">
    <div class="grid-2">
      <div class="card">
        <h2>Volatility &amp; Out-of-Sample Regime Summary</h2>
        <div id="regime-tables"></div>
      </div>
      <div class="card">
        <h2>Interactive What-If Macro Shock Simulator (1-Month Horizon)</h2>
        <div class="sim-box">
          <div style="font-size:12.5px; color:#334155; margin-bottom:10px;">
            Simulate a 1-month macro shock using historical Two-Factor OLS + VIX-regime sensitivity:
          </div>
          <label style="font-size:12px;">Brent (USD) 1-Month Shock: <strong id="lbl-brent">+15%</strong></label><br/>
          <input id="sim-brent" type="range" min="-25" max="35" step="1" value="15" style="width:100%;" oninput="updateSim()" />
          <label style="font-size:12px;">USD/INR 1-Month Move (+ve = INR weakens): <strong id="lbl-fx">+2.0%</strong></label><br/>
          <input id="sim-fx" type="range" min="-4" max="6" step="0.25" value="2" style="width:100%;" oninput="updateSim()" />
          <div style="margin-top:8px; font-size:12px;">
            Volatility Regime:
            <select id="sim-vix" onchange="updateSim()">
              <option value="normal">Normal VIX (&lt; 18.1)</option>
              <option value="high">High VIX (&ge; 18.1)</option>
            </select>
          </div>
          <div class="sim-out">
            <div class="sim-metric"><div class="kpi-label">Est. Nifty 50 Impact</div><div class="kpi-val" id="sim-n50" style="font-size:19px;">--</div></div>
            <div class="sim-metric"><div class="kpi-label">Est. Nifty 500 Impact</div><div class="kpi-val" id="sim-n500" style="font-size:19px;">--</div></div>
          </div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>AI-Assisted Natural Language Question Box (Audit-Verified)</h2>
        <div class="pill-row">
          <span class="pill" onclick="askPreset(this.innerText)">What was the 60-day correlation between crude and Nifty 500 in March 2022?</span>
          <span class="pill" onclick="askPreset(this.innerText)">Is crude priced in INR a better signal than crude in USD?</span>
          <span class="pill" onclick="askPreset(this.innerText)">Does crude or USD/INR lead Nifty returns?</span>
          <span class="pill" onclick="askPreset(this.innerText)">What is the out-of-sample test result?</span>
        </div>
        <div class="nlq-row">
          <input class="nlq-input" id="nlq-input" type="text" placeholder="Ask about any month (e.g. March 2020), regime, beta, or lead-lag..." />
          <button class="tab-btn active" onclick="runNLQ()">Ask</button>
        </div>
        <div class="nlq-answer" id="nlq-answer">Select a sample question above or type your own query to inspect verified metrics.</div>
      </div>

      <div class="card">
        <h2>Investment Committee Commentary &amp; Hedging Rule</h2>
        <p style="font-size:13.5px; margin-top:0;">
          <strong>1. Do not hedge on Brent USD headlines alone:</strong> Unconditional 10-year crude-equity correlation averages near zero because demand crashes (Mar 2020: +0.70) and supply shocks (Jun 2026: -0.58) cancel out.
        </p>
        <p style="font-size:13.5px;">
          <strong>2. Watch the Currency + Volatility Filter:</strong> USD/INR is the reliable stress gauge (-0.35 weekly, -0.52 monthly, -0.82 annual). Under High VIX (&ge; 18.1), Nifty 500 FX beta more than doubles (-0.23 &rarr; -0.56).
        </p>
        <p style="font-size:13.5px; margin-bottom:0;">
          <strong>3. Execution Rule:</strong> Because FX shocks reprice equities at <strong>Lag 0 (same day)</strong>, trigger tactical Nifty 500 downside protection only when <strong>20D USD/INR &gt; +1.0% coincides with India VIX &ge; 18</strong> (validated out-of-sample on 2024–2026).
        </p>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Data Notes, Alignment &amp; Data Dictionary</h2>
    <div id="data-notes" style="font-size:13px; color:#334155;"></div>
    <div id="dd-table" style="overflow-x:auto; margin-top:10px;"></div>
  </div>
</div>

<script>
const DATA = {json.dumps(payload)};
let state = {{ freq: 'weekly', crude: 'brent_inr', win: '60d', corrMethod: 'pearson', scatterX: 'usd_inr_pct' }};

function setStoryTab(secId, btn) {{
  document.querySelectorAll('.story-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.story-sec').forEach(el => {{
    if (secId === 'all' || el.id === secId) el.classList.remove('hidden');
    else el.classList.add('hidden');
  }});
  window.dispatchEvent(new Event('resize'));
}}

function setFreq(f, btn) {{
  state.freq = f;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderHeaderAndKPIs();
  renderHeatmap();
}}
function setCrude(c, btn) {{
  state.crude = c;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderHeaderAndKPIs();
  renderRolling();
  renderLeadLag();
}}
function setWindow(w, btn) {{
  state.win = w;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderRolling();
}}
function setCorrMethod(m, btn) {{
  state.corrMethod = m;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderHeatmap();
}}
function setScatterX(col, btn) {{
  state.scatterX = col;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderScatter();
}}

function renderHeaderAndKPIs() {{
  const km = DATA.results.key_metrics;
  const sig = DATA.results.current_signal;
  document.getElementById('headline-tag').innerText = `Investment Committee Headline Insight · ${{km.start_date}} to ${{km.latest_date}}`;
  document.getElementById('headline-text').innerText = DATA.results.headline_summary.headline;

  const sc = document.getElementById('signal-card');
  sc.className = `signal-card signal-${{sig.level}}`;
  sc.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
      <span style="font-size:11.5px; font-weight:700; color:#475569; text-transform:uppercase;">Live IC Hedge Signal (${{sig.as_of_date}})</span>
      <span class="badge badge-${{sig.level}}">${{sig.status}}</span>
    </div>
    <div style="font-size:13px; color:#1e293b; margin-bottom:6px;">${{sig.rationale}}</div>
    <div style="font-size:12px; color:#475569;">20D USD/INR: <strong>${{sig.fx_20d_pct >= 0 ? '+' : ''}}${{sig.fx_20d_pct}}%</strong> · VIX: <strong>${{sig.india_vix}}</strong> · 20D Brent(INR): <strong>${{sig.brent_inr_20d_pct >= 0 ? '+' : ''}}${{sig.brent_inr_20d_pct}}%</strong></div>`;

  const units = {{ brent_usd: '$/bbl', usd_inr: '₹/$', brent_inr: '₹/bbl', nifty50: 'pts', nifty500: 'pts' }};
  const order = ['brent_usd', 'usd_inr', 'brent_inr', 'nifty50', 'nifty500'];
  document.getElementById('kpi-grid').innerHTML = order.map(k => {{
    const s = km.series[k];
    const pfx = k === 'brent_inr' ? '₹' : (k === 'brent_usd' ? '$' : '');
    const cls = s.ytd_pct >= 0 ? 'pos' : 'neg';
    const sign = s.ytd_pct >= 0 ? '+' : '';
    return `<div class="kpi-card">
      <div class="kpi-label">${{s.label}} (${{units[k]}} · ${{km.latest_date}})</div>
      <div class="kpi-val">${{pfx}}${{s.latest_level.toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}})}}</div>
      <div class="kpi-sub ${{cls}}">YTD: ${{sign}}${{s.ytd_pct.toFixed(2)}}% · 10Y CAGR: ${{s.cagr_pct >= 0 ? '+' : ''}}${{s.cagr_pct.toFixed(1)}}%</div>
    </div>`;
  }}).join('');

  const ps = DATA.results.rolling.pair_stats;
  const pCr = ps[`${{state.crude}}__vs__nifty500`];
  const pFx = ps['usd_inr__vs__nifty50'];
  const fKey = state.freq === 'annual' ? 'weekly' : state.freq;
  const sens = DATA.results.sensitivities[fKey];
  const b50Cr = sens.nifty50[`vs_${{state.crude}}`].params[`${{state.crude}}_ret`];
  const b500Cr = sens.nifty500[`vs_${{state.crude}}`].params[`${{state.crude}}_ret`];
  const b50Fx = sens.nifty50.vs_usd_inr.params.usd_inr_ret;
  const b500Fx = sens.nifty500.vs_usd_inr.params.usd_inr_ret;
  const cLabel = state.crude === 'brent_inr' ? 'Brent (INR)' : 'Brent (USD)';

  document.getElementById('corr-beta-grid').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Current 60D Corr (${{cLabel}} vs Nifty 500)</div>
      <div class="kpi-val">${{pCr.latest_60d >= 0 ? '+' : ''}}${{pCr.latest_60d.toFixed(3)}}</div>
      <div class="kpi-sub" style="color:#475569;">10Y Avg: ${{pCr.mean_60d >= 0 ? '+' : ''}}${{pCr.mean_60d.toFixed(3)}} (${{pCr.min_60d.toFixed(2)}} to +${{pCr.max_60d.toFixed(2)}})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Current 60D Corr (USD/INR vs Nifty 50)</div>
      <div class="kpi-val">${{pFx.latest_60d >= 0 ? '+' : ''}}${{pFx.latest_60d.toFixed(3)}}</div>
      <div class="kpi-sub" style="color:#475569;">10Y Avg: ${{pFx.mean_60d.toFixed(3)}} (Neg ${{pFx.pct_negative_60d}}% of windows)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Nifty 500 / 50 Beta to ${{cLabel}} (${{fKey}})</div>
      <div class="kpi-val">${{b500Cr.toFixed(3)}} / ${{b50Cr.toFixed(3)}}</div>
      <div class="kpi-sub" style="color:#475569;">Newey-West HAC OLS</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Nifty 500 / 50 Beta to USD/INR (${{fKey}})</div>
      <div class="kpi-val">${{b500Fx.toFixed(3)}} / ${{b50Fx.toFixed(3)}}</div>
      <div class="kpi-sub" style="color:#059669;">Monthly FX R²: ${{(DATA.results.sensitivities.monthly.nifty50.vs_usd_inr.r2*100).toFixed(1)}}%</div>
    </div>`;
}}

function renderHeatmap() {{
  const keys = ['brent_usd', 'usd_inr', 'brent_inr', 'nifty50', 'nifty500'];
  const labels = ['Brent (USD)', 'USD/INR', 'Brent (INR)', 'Nifty 50', 'Nifty 500'];
  const matObj = DATA.results.correlations[state.freq];
  const mat = matObj[state.corrMethod];
  const z = keys.map(r => keys.map(c => mat[r][c]));
  const text = z.map(row => row.map(v => v.toFixed(2)));
  document.getElementById('hm-title').innerText = `Return Correlation Heatmap (${{state.freq.toUpperCase()}} · ${{state.corrMethod}})`;
  document.getElementById('hm-note').innerText = `N = ${{matObj.n_obs}} ${{state.freq}} return observations.`;

  Plotly.newPlot('heatmap-chart', [{{
    z, x: labels, y: labels, text, texttemplate: '%{{text}}',
    type: 'heatmap', colorscale: 'RdBu', zmin: -1, zmax: 1
  }}], {{
    paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }}, margin: {{ l: 90, r: 20, t: 15, b: 60 }}
  }}, {{responsive: true}});
}}

function renderTailAndR2() {{
  const tr = DATA.results.spread_and_tail_risk.tail_risk;
  document.getElementById('tail-table').innerHTML = `
    <table>
      <thead><tr><th>Index</th><th>Max DD</th><th>DD Date</th><th>Worst Month</th><th>95% 20D VaR</th><th>Sharpe</th></tr></thead>
      <tbody>
        <tr><td>Nifty 50</td><td>${{tr.nifty50.max_drawdown_pct}}%</td><td>${{tr.nifty50.max_drawdown_date}}</td><td>${{tr.nifty50.worst_month_pct}}%</td><td>${{tr.nifty50.var_95_20d_pct}}%</td><td>${{tr.nifty50.sharpe_approx}}</td></tr>
        <tr><td>Nifty 500</td><td>${{tr.nifty500.max_drawdown_pct}}%</td><td>${{tr.nifty500.max_drawdown_date}}</td><td>${{tr.nifty500.worst_month_pct}}%</td><td>${{tr.nifty500.var_95_20d_pct}}%</td><td>${{tr.nifty500.sharpe_approx}}</td></tr>
      </tbody>
    </table>`;

  const sm = DATA.results.sensitivities.monthly;
  const x = ['Brent (USD)', 'Brent (INR)', 'USD/INR Only', 'Two-Factor'];
  const y50 = [sm.nifty50.vs_brent_usd.r2*100, sm.nifty50.vs_brent_inr.r2*100, sm.nifty50.vs_usd_inr.r2*100, sm.nifty50.two_factor_usd_fx.r2*100];
  const y500 = [sm.nifty500.vs_brent_usd.r2*100, sm.nifty500.vs_brent_inr.r2*100, sm.nifty500.vs_usd_inr.r2*100, sm.nifty500.two_factor_usd_fx.r2*100];

  Plotly.newPlot('r2-chart', [
    {{ x, y: y50, name: 'Nifty 50', type: 'bar', marker: {{ color: '#818cf8' }}, text: y50.map(v=>v.toFixed(1)+'%'), textposition: 'auto' }},
    {{ x, y: y500, name: 'Nifty 500', type: 'bar', marker: {{ color: '#38bdf8' }}, text: y500.map(v=>v.toFixed(1)+'%'), textposition: 'auto' }}
  ], {{
    barmode: 'group', paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }}, yaxis: {{ title: 'Monthly R² (%)', range: [0, 38], gridcolor: '#1f2937' }},
    legend: {{ orientation: 'h', y: 1.15 }}, margin: {{ l: 50, r: 15, t: 20, b: 40 }}
  }}, {{responsive: true}});
}}

function renderRolling() {{
  const minDate = document.getElementById('date-focus').value;
  const r = DATA.rolling;
  const startIdx = minDate === 'all' ? 0 : r.dates.findIndex(d => d >= minDate);
  const dates = r.dates.slice(startIdx);
  const cLabel = state.crude === 'brent_inr' ? 'Brent (INR)' : 'Brent (USD)';
  const wLabel = state.win === '60d' ? '60-Day' : '180-Day';
  document.getElementById('roll-title').innerText = `${{wLabel}} Rolling Correlations Over Time (${{cLabel}} & USD/INR)`;

  const traces = [
    {{ x: dates, y: r[`${{state.crude}}__vs__nifty500_${{state.win}}`].slice(startIdx), name: `${{cLabel}} vs Nifty 500`, type: 'scatter', line: {{ color: '#38bdf8', width: 2.3 }} }},
    {{ x: dates, y: r[`${{state.crude}}__vs__nifty50_${{state.win}}`].slice(startIdx), name: `${{cLabel}} vs Nifty 50`, type: 'scatter', line: {{ color: '#818cf8', width: 1.7 }} }},
    {{ x: dates, y: r[`usd_inr__vs__nifty50_${{state.win}}`].slice(startIdx), name: `USD/INR vs Nifty 50`, type: 'scatter', line: {{ color: '#f43f5e', width: 2.0 }} }}
  ];
  const events = DATA.results.rolling.macro_events.filter(ev => minDate === 'all' || ev.date >= minDate);
  const shapes = [
    {{ type: 'line', x0: dates[0], x1: dates[dates.length-1], y0: 0, y1: 0, line: {{ color: '#64748b', width: 1, dash: 'dash' }} }},
    ...events.map(ev => ({{ type: 'line', x0: ev.date, x1: ev.date, y0: -1, y1: 1, line: {{ color: '#fbbf24', width: 1.1, dash: 'dot' }} }}))
  ];
  const annotations = events.map((ev, i) => ({{
    x: ev.date, y: i % 2 === 0 ? 0.9 : -0.88, text: ev.title.split('&')[0].slice(0,20),
    showarrow: false, font: {{ size: 10, color: '#fde68a' }}, bgcolor: 'rgba(15,23,42,0.85)'
  }}));

  Plotly.newPlot('rolling-chart', traces, {{
    paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }}, yaxis: {{ range: [-1, 1], title: 'Rolling Correlation', gridcolor: '#1f2937' }},
    xaxis: {{ gridcolor: '#1f2937' }},
    shapes, annotations, hovermode: 'x unified',
    legend: {{ orientation: 'h', y: 1.1 }}, margin: {{ l: 55, r: 15, t: 30, b: 35 }}
  }}, {{responsive: true}});

  Plotly.newPlot('beta-chart', [
    {{ x: dates, y: r.beta_60d_n500_usd_inr.slice(startIdx), name: 'Nifty 500 Beta to USD/INR (60D)', type: 'scatter', line: {{ color: '#f43f5e', width: 2.0 }} }},
    {{ x: dates, y: r.beta_60d_n500_brent_inr.slice(startIdx), name: 'Nifty 500 Beta to Brent INR (60D)', type: 'scatter', line: {{ color: '#38bdf8', width: 1.7 }} }}
  ], {{
    paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }}, yaxis: {{ title: 'Rolling 60D Beta', gridcolor: '#1f2937' }},
    xaxis: {{ gridcolor: '#1f2937' }},
    shapes: [{{ type: 'line', x0: dates[0], x1: dates[dates.length-1], y0: 0, y1: 0, line: {{ color: '#64748b', width: 1, dash: 'dash' }} }}],
    hovermode: 'x unified', legend: {{ orientation: 'h', y: 1.15 }}, margin: {{ l: 55, r: 15, t: 20, b: 35 }}
  }}, {{responsive: true}});
}}

function renderLeadLag() {{
  const pname = `${{state.crude}}__vs__nifty500`;
  const cLabel = state.crude === 'brent_inr' ? 'Brent (INR)' : 'Brent (USD)';
  const arr = DATA.results.lead_lag.daily_lags[pname];
  const gr = DATA.results.lead_lag.granger_causality[pname];
  document.getElementById('ll-title').innerText = `Lead-Lag Cross-Correlation: ${{cLabel}} → Nifty 500`;
  document.getElementById('granger-note').innerText = `Granger Causality min p-val (lags 1–5): ${{gr.x_causes_y_min_p.toFixed(5)}} (${{gr.x_causes_y_best_lag}}); reverse p = ${{gr.y_causes_x_min_p.toFixed(5)}}.`;

  Plotly.newPlot('leadlag-chart', [{{
    x: arr.map(d => d.lag), y: arr.map(d => d.corr), type: 'bar',
    marker: {{ color: arr.map(d => d.lag === 0 ? '#38bdf8' : (d.lag > 0 ? '#f59e0b' : '#64748b')) }}
  }}], {{
    paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }}, xaxis: {{ title: 'Lag k (Days): +k = Macro leads Equity', gridcolor: '#1f2937' }},
    yaxis: {{ title: 'Correlation', gridcolor: '#1f2937' }}, margin: {{ l: 55, r: 15, t: 20, b: 45 }}
  }}, {{responsive: true}});
}}

function renderScatter() {{
  const minDate = document.getElementById('date-focus').value;
  const ws = DATA.weekly_scatter;
  const idxs = ws.dates.map((d, i) => (minDate === 'all' || d >= minDate) ? i : -1).filter(i => i >= 0);
  const xs = idxs.map(i => ws[state.scatterX][i]);
  const ys = idxs.map(i => ws.nifty500_pct[i]);
  const dates = idxs.map(i => ws.dates[i]);

  const n = xs.length;
  const mx = xs.reduce((a,b)=>a+b,0)/n, my = ys.reduce((a,b)=>a+b,0)/n;
  let num = 0, den = 0;
  for (let i=0; i<n; i++) {{ num += (xs[i]-mx)*(ys[i]-my); den += (xs[i]-mx)*(xs[i]-mx); }}
  const slope = den > 0 ? num / den : 0;
  const intercept = my - slope * mx;
  const xMin = Math.min(...xs), xMax = Math.max(...xs);

  const years = [...new Set(dates.map(d => d.slice(0, 4)))];
  const palette = ['#60a5fa','#38bdf8','#f472b6','#ef4444','#4ade80','#2dd4bf','#fbbf24','#fb923c','#a78bfa','#94a3b8','#34d399'];
  const scatterTraces = years.map((yr, idx) => {{
    const pts = idxs.filter(i => ws.dates[i].startsWith(yr));
    return {{
      x: pts.map(i => ws[state.scatterX][i]),
      y: pts.map(i => ws.nifty500_pct[i]),
      text: pts.map(i => ws.dates[i]),
      mode: 'markers', type: 'scatter', name: yr,
      marker: {{ color: palette[idx % palette.length], opacity: 0.78, size: 6 }}
    }};
  }});
  scatterTraces.push({{ x: [xMin, xMax], y: [slope*xMin+intercept, slope*xMax+intercept], mode: 'lines', name: `OLS β=${{slope.toFixed(2)}}`, line: {{ color: '#f8fafc', width: 2.5 }} }});

  Plotly.newPlot('scatter-chart', scatterTraces, {{
    paper_bgcolor: '#0b1120', plot_bgcolor: '#111827',
    font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: state.scatterX === 'usd_inr_pct' ? 'Weekly USD/INR Return (%)' : 'Weekly Brent (INR) Return (%)', gridcolor: '#1f2937' }},
    yaxis: {{ title: 'Weekly Nifty 500 Return (%)', gridcolor: '#1f2937' }},
    legend: {{ orientation: 'v', x: 1.02, y: 1 }}, margin: {{ l: 55, r: 95, t: 25, b: 45 }}
  }}, {{responsive: true}});
}}

function updateSim() {{
  const b = parseFloat(document.getElementById('sim-brent').value);
  const fx = parseFloat(document.getElementById('sim-fx').value);
  const vixMode = document.getElementById('sim-vix').value;
  document.getElementById('lbl-brent').innerText = `${{b >= 0 ? '+' : ''}}${{b}}%`;
  document.getElementById('lbl-fx').innerText = `${{fx >= 0 ? '+' : ''}}${{fx.toFixed(2)}}%`;

  const sm = DATA.results.sensitivities.monthly;
  const vr = DATA.results.regimes.vix_regimes;
  const mult = vixMode === 'normal' ? 1.0 : Math.abs(vr[0].beta_n500_usd_inr / vr[1].beta_n500_usd_inr);

  const est50 = sm.nifty50.two_factor_usd_fx.params.brent_usd_ret * b + (sm.nifty50.two_factor_usd_fx.params.usd_inr_ret * mult) * fx;
  const est500 = sm.nifty500.two_factor_usd_fx.params.brent_usd_ret * b + (sm.nifty500.two_factor_usd_fx.params.usd_inr_ret * mult) * fx;

  const el50 = document.getElementById('sim-n50');
  const el500 = document.getElementById('sim-n500');
  el50.innerText = `${{est50 >= 0 ? '+' : ''}}${{est50.toFixed(2)}}%`;
  el50.className = `kpi-val ${{est50 >= 0 ? 'pos' : 'neg'}}`;
  el500.innerText = `${{est500 >= 0 ? '+' : ''}}${{est500.toFixed(2)}}%`;
  el500.className = `kpi-val ${{est500 >= 0 ? 'pos' : 'neg'}}`;
}}

function renderRegimesAndNotes() {{
  const vr = DATA.results.regimes.vix_regimes;
  const oos = DATA.results.out_of_sample;
  const tr = oos.train_2016_2023, te = oos.test_2024_latest, ftr = oos.fx_vix_train, fte = oos.fx_vix_test;

  document.getElementById('regime-tables').innerHTML = `
    <table>
      <thead><tr><th>Volatility Regime</th><th>Days %</th><th>N500 Ann Ret</th><th>N500 Vol</th><th>FX Beta (N500)</th></tr></thead>
      <tbody>${{vr.map(r => `<tr>
        <td>${{r.regime}}</td><td>${{r.pct_of_sample}}%</td>
        <td>${{r.nifty500_ann_ret_pct >= 0 ? '+' : ''}}${{r.nifty500_ann_ret_pct}}%</td>
        <td>${{r.nifty500_ann_vol_pct}}%</td><td><strong>${{r.beta_n500_usd_inr.toFixed(3)}}</strong></td>
      </tr>`).join('')}}</tbody>
    </table>
    <div style="margin-top:12px; font-size:12px; color:#334155;"><strong>Out-of-Sample Hedge Rules</strong> (Fwd 20D Nifty 500):</div>
    <table>
      <thead><tr><th>Rule &amp; Split</th><th>Alert Days</th><th>Fwd 20D (ON)</th><th>Fwd 20D (OFF)</th><th>Neg Prob (ON)</th></tr></thead>
      <tbody>
        <tr><td>Crude+FX Train (2016–23)</td><td>${{tr.alert_pct}}%</td><td>${{tr.alert_on_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{tr.alert_off_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{tr.alert_on_n500_neg_prob_pct ?? 'N/A'}}%</td></tr>
        <tr><td>Crude+FX OOS (2024–26)</td><td>${{te.alert_pct}}%</td><td>${{te.alert_on_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{te.alert_off_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{te.alert_on_n500_neg_prob_pct ?? 'N/A'}}%</td></tr>
        <tr><td>FX+VIX Train (2016–23)</td><td>${{ftr.alert_pct}}%</td><td>${{ftr.alert_on_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{ftr.alert_off_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{ftr.alert_on_n500_neg_prob_pct ?? 'N/A'}}%</td></tr>
        <tr><td>FX+VIX OOS (2024–26)</td><td>${{fte.alert_pct}}%</td><td>${{fte.alert_on_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{fte.alert_off_n500_fwd20d_mean_pct ?? 'N/A'}}%</td><td>${{fte.alert_on_n500_neg_prob_pct ?? 'N/A'}}%</td></tr>
      </tbody>
    </table>`;

  const am = DATA.cleaning.alignment_meta;
  const km = DATA.results.key_metrics;
  document.getElementById('data-notes').innerHTML = `
    <strong>Sources:</strong> Yahoo Finance public feeds (<code>BZ=F</code>, <code>INR=X</code>, <code>^NSEI</code>, <code>^CRSLDX</code>, <code>^INDIAVIX</code>).
    <strong>Range:</strong> ${{km.start_date}} to ${{km.latest_date}} (${{DATA.daily_sample_count.toLocaleString()}} NSE trading days).
    <strong>Index Basis:</strong> Price Return indices (excludes dividend yield; daily/weekly correlations invariant).
    <strong>Holiday Handling:</strong> Aligned to Indian NSE equity calendar; Brent forward-filled on ${{am.nse_days_brent_ffilled}} US/UK holiday sessions, USD/INR on ${{am.nse_days_usd_inr_ffilled}} sessions.
  `;
  document.getElementById('dd-table').innerHTML = `
    <table>
      <thead><tr><th>Field</th><th>Unit</th><th>Source / Formula</th><th>Description</th></tr></thead>
      <tbody>${{DATA.data_dict.map(d => `<tr><td><code>${{d.Field}}</code></td><td>${{d.Unit}}</td><td>${{d['Source / Formula']}}</td><td>${{d.Description}}</td></tr>`).join('')}}</tbody>
    </table>`;
}}

function exportSummaryCSV() {{
  const rows = [['Series','Latest_Level','YTD_Pct','10Y_CAGR_Pct','Ann_Vol_Pct']];
  Object.values(DATA.results.key_metrics.series).forEach(s => {{
    rows.push([s.label, s.latest_level, s.ytd_pct, s.cagr_pct, s.ann_vol_pct]);
  }});
  const csv = rows.map(r => r.join(',')).join('\\n');
  const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'crude_rupee_nifty_summary_stats.csv'; a.click();
  URL.revokeObjectURL(url);
}}

function askPreset(txt) {{ document.getElementById('nlq-input').value = txt; runNLQ(); }}

function runNLQ() {{
  const q = document.getElementById('nlq-input').value.trim();
  const ql = q.toLowerCase();
  const box = document.getElementById('nlq-answer');
  if (!ql) return;

  const months = {{january:'01',jan:'01',february:'02',feb:'02',march:'03',mar:'03',april:'04',apr:'04',may:'05',june:'06',jun:'06',july:'07',jul:'07',august:'08',aug:'08',september:'09',sep:'09',october:'10',oct:'10',november:'11',nov:'11',december:'12',dec:'12'}};
  const mMatch = ql.match(/\\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|october|oct|november|nov|december|dec)\\s+(20\\d{{2}})\\b/);
  if (mMatch) {{
    const ym = `${{mMatch[2]}}-${{months[mMatch[1]]}}`;
    const row = DATA.monthly_snap.find(r => r.ym === ym);
    if (row) {{
      box.innerHTML = `In <strong>${{ym}}</strong>, the 60-day rolling correlation between <strong>Brent (INR)</strong> and <strong>Nifty 500</strong> averaged <strong>${{row.brent_inr_n500_60d.toFixed(3)}}</strong> (month-end: <strong>${{row.brent_inr_n500_end.toFixed(3)}}</strong>), while USD/INR vs Nifty 50 averaged <strong>${{row.usd_inr_n50_60d.toFixed(3)}}</strong>.<div class="audit-box"><strong>Audit Trail:</strong> Monthly snapshot table (${{ym}}, N=${{row.n_days}} NSE trading days).</div>`;
      return;
    }}
  }}
  if (ql.includes('usd') && ql.includes('inr') && (ql.includes('better') || ql.includes('signal'))) {{
    const sw = DATA.results.sensitivities.weekly, sm = DATA.results.sensitivities.monthly, rc = DATA.results.regimes.crude_regimes[0];
    box.innerHTML = `<strong>Nuanced Finding:</strong> Unconditionally, multiplying Brent × USD/INR gives near-zero R² (<strong>${{(sw.nifty500.vs_brent_inr.r2*100).toFixed(2)}}%</strong> vs <strong>${{(sw.nifty500.vs_brent_usd.r2*100).toFixed(2)}}%</strong>) because Brent's 42% vol drowns out FX's 6% vol. However, in <strong>Rising Crude regimes</strong>, Brent (INR) sharpens negative Nifty 50 correlation (${{rc.corr_brent_inr_n50.toFixed(3)}} vs ${{rc.corr_brent_usd_n50.toFixed(3)}} USD), and a <strong>two-factor model</strong> reaches <strong>${{(sm.nifty500.two_factor_usd_fx.r2*100).toFixed(1)}}%</strong> monthly R²!<div class="audit-box"><strong>Audit Trail:</strong> Weekly & Monthly Newey-West HAC OLS + Rising Crude slice.</div>`;
    return;
  }}
  if (ql.includes('lead') || ql.includes('lag') || ql.includes('first') || ql.includes('granger')) {{
    const pname = 'brent_inr__vs__nifty500', arr = DATA.results.lead_lag.daily_lags[pname], gr = DATA.results.lead_lag.granger_causality[pname];
    box.innerHTML = `Daily cross-correlation at Lag 0 is <strong>${{arr.find(d=>d.lag===0).corr.toFixed(4)}}</strong> and peaks at <strong>Lag +1 (${{arr.find(d=>d.lag===1).corr.toFixed(4)}})</strong> due to ICE Brent closing after NSE (15:30 IST). Bidirectional Granger causality is significant (p = <strong>${{gr.x_causes_y_min_p.toFixed(5)}}</strong>).<div class="audit-box"><strong>Audit Trail:</strong> Lead-lag cross-correlation & SSR F-test Granger results.</div>`;
    return;
  }}
  if (ql.includes('out-of-sample') || ql.includes('oos') || ql.includes('test')) {{
    const oos = DATA.results.out_of_sample;
    box.innerHTML = `<strong>Out-of-Sample Rules:</strong> Naive Crude+FX broke down in 2024–26 (${{oos.test_2024_latest.alert_on_n500_fwd20d_mean_pct}}% ON vs ${{oos.test_2024_latest.alert_off_n500_fwd20d_mean_pct}}% OFF), whereas <strong>FX+VIX Stress</strong> (${{oos.fx_vix_rule_definition}}) maintained downside separation (${{oos.fx_vix_test.alert_on_n500_fwd20d_mean_pct}}% ON vs ${{oos.fx_vix_test.alert_off_n500_fwd20d_mean_pct}}% OFF).<div class="audit-box"><strong>Audit Trail:</strong> Out-of-sample evaluation (2024–latest).</div>`;
    return;
  }}
  const cw = DATA.results.correlations.weekly.pearson;
  box.innerHTML = `<strong>Weekly Return Correlations (10Y):</strong> Brent(USD)–Nifty 50 = <strong>${{cw.brent_usd.nifty50.toFixed(3)}}</strong> | Brent(INR)–Nifty 500 = <strong>${{cw.brent_inr.nifty500.toFixed(3)}}</strong> | USD/INR–Nifty 50 = <strong>${{cw.usd_inr.nifty50.toFixed(3)}}</strong>.<div class="audit-box"><strong>Audit Trail:</strong> Full-sample weekly Pearson matrix (N=${{DATA.results.correlations.weekly.n_obs}} weeks).</div>`;
}}

renderHeaderAndKPIs();
renderHeatmap();
renderTailAndR2();
renderRolling();
renderLeadLag();
renderScatter();
updateSim();
renderRegimesAndNotes();
</script>
</body>
</html>
"""
    out_path = OUT_DIR / "Crude_Rupee_Nifty_Dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved upgraded standalone HTML dashboard: {out_path}")


if __name__ == "__main__":
    main()
