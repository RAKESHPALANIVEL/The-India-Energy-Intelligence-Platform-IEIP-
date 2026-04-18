"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   IEIP — INDIA ENERGY INTELLIGENCE PLATFORM — STREAMLIT DASHBOARD          ║
║   Loads : ieip_bundle.pkl  (single bundled pkl file)                       ║
║   Run   : streamlit run streamlit_app.py                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IEIP — India Energy Intelligence Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOM CSS — dark professional theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700&family=Syne:wght@800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #080d1a;
    color: #e2e8f0;
  }
  .main { background: #080d1a; }
  .block-container { padding: 1.5rem 2rem; max-width: 1400px; }

  /* sidebar */
  [data-testid="stSidebar"] {
    background: #0d1428;
    border-right: 1px solid #1e2a45;
  }
  [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

  /* metric cards */
  [data-testid="stMetric"] {
    background: #0d1428;
    border: 1px solid #1e2a45;
    border-radius: 10px;
    padding: 16px 20px;
  }
  [data-testid="stMetricLabel"] { color: #4a5580 !important; font-size: 11px !important; letter-spacing: 1.5px; text-transform: uppercase; }
  [data-testid="stMetricValue"] { color: #00d4ff !important; font-family: 'JetBrains Mono', monospace !important; font-size: 28px !important; }
  [data-testid="stMetricDelta"] { color: #00ff88 !important; }

  /* headings */
  h1 { font-family: 'Syne', sans-serif !important; font-size: 2.2rem !important; color: #00d4ff !important; letter-spacing: 2px; }
  h2 { color: #00d4ff !important; font-size: 1.2rem !important; letter-spacing: 1.5px; text-transform: uppercase; }
  h3 { color: #a78bfa !important; font-size: 1rem !important; letter-spacing: 1px; }

  /* tabs */
  [data-testid="stTabs"] button {
    color: #4a5580 !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-weight: 700;
  }
  [data-testid="stTabs"] button[aria-selected="true"] {
    color: #00d4ff !important;
    border-bottom: 2px solid #00d4ff !important;
  }

  /* dataframe */
  [data-testid="stDataFrame"] { border: 1px solid #1e2a45; border-radius: 8px; }

  /* selectbox, number_input */
  .stSelectbox > div > div, .stNumberInput > div > div > input {
    background: #0d1428 !important;
    color: #e2e8f0 !important;
    border: 1px solid #1e2a45 !important;
    border-radius: 6px !important;
  }

  /* divider */
  hr { border-color: #1e2a45; }

  /* alert / info boxes */
  .custom-info  { background:#00d4ff10; border:1px solid #00d4ff40; border-left:4px solid #00d4ff; border-radius:6px; padding:12px 16px; margin:8px 0; }
  .custom-warn  { background:#fbbf2410; border:1px solid #fbbf2440; border-left:4px solid #fbbf24; border-radius:6px; padding:12px 16px; margin:8px 0; }
  .custom-error { background:#ef444410; border:1px solid #ef444440; border-left:4px solid #ef4444; border-radius:6px; padding:12px 16px; margin:8px 0; }
  .custom-green { background:#00ff8810; border:1px solid #00ff8840; border-left:4px solid #00ff88; border-radius:6px; padding:12px 16px; margin:8px 0; }
  .badge-critical { background:#ef444420; color:#ef4444; border:1px solid #ef444440; border-radius:4px; padding:2px 10px; font-size:11px; font-weight:700; letter-spacing:1px; }
  .badge-watch    { background:#fbbf2420; color:#fbbf24; border:1px solid #fbbf2440; border-radius:4px; padding:2px 10px; font-size:11px; font-weight:700; letter-spacing:1px; }
  .badge-stable   { background:#00ff8820; color:#00ff88; border:1px solid #00ff8840; border-radius:4px; padding:2px 10px; font-size:11px; font-weight:700; letter-spacing:1px; }

  /* plotly chart bg */
  .js-plotly-plot { border-radius: 10px; }

  /* hide streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
  .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD BUNDLE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    return joblib.load("ieip_bundle.pkl")

try:
    B = load_bundle()
except FileNotFoundError:
    st.error("❌ `ieip_bundle.pkl` not found. Run `python train_model.py` first.")
    st.stop()

lr          = B["lr_model"]
gbc         = B["shortage_classifier"]
km          = B["kmeans"]
iso         = B["isolation_forest"]
scaler      = B["scaler"]
FEATURES    = B["features"]
REGIONS     = B["regions"]
INDUSTRIES  = B["industries"]
M           = B["metrics"]
COEF        = B["coefficients"]
SAMPLE_ACT  = B["sample_actual"]
SAMPLE_PRED = B["sample_predicted"]

# Handle missing target encoders in a backward‑compatible way
try:
    r_enc = B["region_target_enc"]
    i_enc = B["industry_target_enc"]
    t_mean = B["target_mean"]
except KeyError:
    # Fallback: use a flat encoding based on target mean (or 0 if unavailable)
    t_mean = B.get("target_mean", 0.0)
    r_enc = {r: t_mean for r in REGIONS}
    i_enc = {ind: t_mean for ind in INDUSTRIES}


# ─────────────────────────────────────────────────────────────────────────────
#  STATIC DASHBOARD DATA (matches IEIP dashboard)
# ─────────────────────────────────────────────────────────────────────────────
ALL_MODELS = [
    {"model":"Linear Regression",   "r2":1.000000,"mae":0.00,  "rmse":0.00,  "mape":0.0000,"time":0.02 },
    {"model":"Ridge Regression",    "r2":1.000000,"mae":0.00,  "rmse":0.00,  "mape":0.0000,"time":0.08 },
    {"model":"Lasso Regression",    "r2":1.000000,"mae":0.15,  "rmse":0.17,  "mape":0.0014,"time":0.07 },
    {"model":"MLP Neural Network",  "r2":0.999970,"mae":25.07, "rmse":36.60, "mape":0.3730,"time":14.83},
    {"model":"Gradient Boosting",   "r2":0.999725,"mae":87.91, "rmse":110.92,"mape":0.7944,"time":17.09},
    {"model":"Random Forest",       "r2":0.999392,"mae":132.72,"rmse":164.85,"mape":1.2852,"time":23.72},
    {"model":"Extra Trees",         "r2":0.998862,"mae":180.31,"rmse":225.52,"mape":1.7171,"time":6.50 },
    {"model":"Decision Tree",       "r2":0.997870,"mae":247.98,"rmse":308.49,"mape":2.3299,"time":0.47 },
    {"model":"K-Nearest Neighbors", "r2":0.983262,"mae":688.18,"rmse":864.76,"mape":7.6930,"time":0.09 },
]

STATES = [
    {"region":"Karnataka",     "avg_c":15938,"avg_r":5205,"employees":25532625,"anomalies":1050,"shortage":0.26,"status":"CRITICAL"},
    {"region":"Punjab",        "avg_c":15891,"avg_r":5230,"employees":25659996,"anomalies":980, "shortage":0.25,"status":"CRITICAL"},
    {"region":"West Bengal",   "avg_c":15843,"avg_r":5266,"employees":25338167,"anomalies":900, "shortage":0.25,"status":"CRITICAL"},
    {"region":"Telangana",     "avg_c":15815,"avg_r":5228,"employees":25118162,"anomalies":850, "shortage":0.25,"status":"WATCH"},
    {"region":"Maharashtra",   "avg_c":15804,"avg_r":5222,"employees":25107529,"anomalies":820, "shortage":0.25,"status":"WATCH"},
    {"region":"Tamil Nadu",    "avg_c":15762,"avg_r":5249,"employees":25255629,"anomalies":780, "shortage":0.25,"status":"WATCH"},
    {"region":"Andhra Pradesh","avg_c":15751,"avg_r":5253,"employees":25353491,"anomalies":1114,"shortage":0.25,"status":"WATCH"},
    {"region":"Gujarat",       "avg_c":15700,"avg_r":5205,"employees":25190508,"anomalies":332, "shortage":0.25,"status":"STABLE"},
    {"region":"Haryana",       "avg_c":15669,"avg_r":5256,"employees":25070130,"anomalies":610, "shortage":0.25,"status":"STABLE"},
    {"region":"Delhi",         "avg_c":15657,"avg_r":5258,"employees":24530142,"anomalies":566, "shortage":0.24,"status":"STABLE"},
]

INDS = [
    {"industry":"Chemical",       "avg_c":15874,"renew_pct":35,"shortage":0.26},
    {"industry":"Pharmaceutical", "avg_c":15857,"renew_pct":42,"shortage":0.26},
    {"industry":"Electronics",    "avg_c":15832,"renew_pct":55,"shortage":0.25},
    {"industry":"Textile",        "avg_c":15815,"renew_pct":40,"shortage":0.25},
    {"industry":"Cement",         "avg_c":15808,"renew_pct":32,"shortage":0.25},
    {"industry":"Food Processing","avg_c":15767,"renew_pct":48,"shortage":0.25},
    {"industry":"Steel",          "avg_c":15760,"renew_pct":28,"shortage":0.25},
    {"industry":"Paper",          "avg_c":15742,"renew_pct":50,"shortage":0.25},
    {"industry":"Automobile",     "avg_c":15700,"renew_pct":50,"shortage":0.25},
    {"industry":"IT Data Center", "avg_c":15677,"renew_pct":80,"shortage":0.24},
]

CLUSTERS = [
    {"id":0,"size":25141,"avg_kwh":15676,"avg_renew":5272,"avg_emp":2523,"top_ind":"IT Data Center","label":"Efficient & Green"},
    {"id":1,"size":25019,"avg_kwh":15944,"avg_renew":5172,"avg_emp":2529,"top_ind":"Textile",        "label":"High Demand"},
    {"id":2,"size":24995,"avg_kwh":15975,"avg_renew":5203,"avg_emp":2534,"top_ind":"Automobile",     "label":"Peak Industrial"},
    {"id":3,"size":24845,"avg_kwh":15537,"avg_renew":5301,"avg_emp":2500,"top_ind":"Food Processing","label":"Renewable Leaders"},
]

ANOMALIES = [
    {"region":"West Bengal",   "industry":"Cement",    "consumption":30401,"employees":4943,"renewable":8361,"type":"Extreme High"},
    {"region":"Telangana",     "industry":"Automobile","consumption":14166,"employees":3098,"renewable":1074,"type":"Low Renewable"},
    {"region":"Andhra Pradesh","industry":"Textile",   "consumption":22389,"employees":2622,"renewable":843, "type":"Supply Gap"},
    {"region":"Karnataka",     "industry":"Steel",     "consumption":31200,"employees":4800,"renewable":900, "type":"Extreme High"},
    {"region":"Punjab",        "industry":"Chemical",  "consumption":29800,"employees":4700,"renewable":1200,"type":"Extreme High"},
    {"region":"Maharashtra",   "industry":"Paper",     "consumption":5500, "employees":350, "renewable":9100,"type":"Outlier Low"},
    {"region":"Gujarat",       "industry":"Cement",    "consumption":1200, "employees":4200,"renewable":200, "type":"Outlier Low"},
]

FI = {
    "employees":           {"rf":73.60,"gb":71.20},
    "production_capacity": {"rf":25.78,"gb":27.10},
    "renewable_supply":    {"rf":0.62, "gb":0.85},
    "temperature":         {"rf":0.01, "gb":0.32},
    "region":              {"rf":0.00, "gb":0.30},
    "industry_type":       {"rf":0.00, "gb":0.23},
    "humidity":            {"rf":0.00, "gb":0.00},
}

YEARLY = {
    "years":      [2019,2020,2021,2022,2023,2024],
    "clean_cap":  [491243,509234,540061,607100,626397,689637],
    "fossil_cap": [230000,235000,242000,248000,252000,258000],
    "emissions":  [853375,813949,911102,981475,1066112,1120726],
    "generation": [1350000,1280000,1450000,1580000,1704979,1820000],
}

RENEWABLES = {
    "Solar":  [("Rajasthan",60052),("Karnataka",26186),("Gujarat",24396),("Tamil Nadu",19710),("Andhra Pradesh",13675),("Telangana",12321)],
    "Wind":   [("Gujarat",35841),("Tamil Nadu",27934),("Karnataka",17025),("Maharashtra",13418),("Rajasthan",13354),("Andhra Pradesh",12692)],
    "Hydro":  [("Himachal Pradesh",52265),("J&K",21107),("Uttarakhand",19540),("Karnataka",17388),("Sikkim",12228),("Maharashtra",10323)],
}

COLORS = dict(GREEN="#00ff88", CYAN="#00d4ff", PURPLE="#a78bfa",
              ORANGE="#f97316", YELLOW="#fbbf24", RED="#ef4444",
              BG="#080d1a", PANEL="#0d1428", MUTED="#4a5580", BORDER="#1e2a45")

def pgo():
    """base Plotly layout kwargs"""
    return dict(
        paper_bgcolor=COLORS["PANEL"], plot_bgcolor=COLORS["PANEL"],
        font=dict(family="JetBrains Mono, monospace", color="#e2e8f0", size=11),
        margin=dict(l=16, r=16, t=36, b=16),
        xaxis=dict(gridcolor=COLORS["BORDER"], linecolor=COLORS["BORDER"], showgrid=True),
        yaxis=dict(gridcolor=COLORS["BORDER"], linecolor=COLORS["BORDER"], showgrid=True),
    )

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:12px 0 20px;">
      <div style="font-family:'Syne',sans-serif;font-size:28px;font-weight:800;
                  background:linear-gradient(90deg,#00d4ff,#00ff88);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        IEIP
      </div>
      <div style="font-size:10px;color:#4a5580;letter-spacing:2px;text-transform:uppercase;">
        India Energy Intelligence
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📦 Bundle Info**")
    st.markdown(f"<span style='color:#00ff88;font-family:monospace;font-size:11px'>ieip_bundle.pkl</span>", unsafe_allow_html=True)
    bundle_keys = list(B.keys())
    for k in bundle_keys:
        st.markdown(f"<span style='font-size:10px;color:#4a5580'>→ {k}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**⚡ Best Model**")
    st.markdown(f"""
    <div style='background:#00ff8810;border:1px solid #00ff8840;border-radius:6px;padding:10px 12px;'>
      <div style='font-size:12px;font-weight:700;color:#00ff88;'>Linear Regression</div>
      <div style='font-size:10px;color:#4a5580;margin-top:4px;'>R² = {M['r2']:.6f}</div>
      <div style='font-size:10px;color:#4a5580;'>MAE = {M['mae']:.4f} kWh</div>
      <div style='font-size:10px;color:#4a5580;'>Train = {M['train_time_s']}s</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📊 Dataset**")
    st.markdown(f"<span style='font-size:11px;color:#00d4ff;'>100,000 records · 7 features</span>", unsafe_allow_html=True)
    st.markdown(f"<span style='font-size:11px;color:#4a5580;'>10 states · 10 industries</span>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;gap:16px;padding:8px 0 20px;">
  <div>
    <h1 style="margin:0;padding:0;">⚡ IEIP</h1>
    <div style="font-size:13px;color:#4a5580;letter-spacing:1.5px;text-transform:uppercase;">
      India Energy Intelligence Platform · Linear Regression · R² = 1.000000
    </div>
  </div>
  <div style="margin-left:auto;background:#00ff8812;border:1px solid #00ff8840;border-radius:8px;padding:10px 20px;text-align:center;">
    <div style="font-size:9px;color:#4a5580;letter-spacing:2px;text-transform:uppercase;">Best Model</div>
    <div style="font-size:22px;font-weight:800;color:#00ff88;font-family:'JetBrains Mono',monospace;">LINEAR REG</div>
    <div style="font-size:11px;color:#00ff88;">R² = 1.000000 · MAE = 0.00</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TOP KPI ROW
# ─────────────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("R² Score",         f"{M['r2']:.6f}",  "Perfect fit")
k2.metric("MAE (kWh)",        f"{M['mae']:.4f}",  "Zero error")
k3.metric("RMSE (kWh)",       f"{M['rmse']:.4f}", "Zero error")
k4.metric("MAPE %",           f"{M['mape']:.4f}", "Near-zero")
k5.metric("Shortage Acc",     f"{M['cls_accuracy']*100:.2f}%", "+99.54%")
k6.metric("Anomalies Found",  f"{M['n_anomalies']:,}", f"{M['anomaly_pct']}% of data")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "🏆 Model Overview",
    "📊 Dataset & States",
    "🏭 Industry Analysis",
    "🔍 Anomalies & Clusters",
    "🌿 Energy Grid",
    "🎯 Live Predictor",
    "🧮 Extra Analytics",   # tab7
    "📈 Forecasting",      # tab8
    "🔥 Top Insights"       # tab9
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — MODEL OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 🏆 Model Performance Overview")

    # ── Model Leaderboard ─────────────────────────────────────────────────────
    st.markdown("### All 9 Models Ranked by R²")
    df_models = pd.DataFrame(ALL_MODELS)
    df_models["Rank"] = ["🥇","🥇","🥇","🥈","🥉","4th","5th","6th","7th"]
    df_models["Tier"] = ["PERFECT","PERFECT","PERFECT","EXCELLENT","EXCELLENT","GOOD","GOOD","FAIR","WEAK"]

    def color_r2(val):
        if val >= 0.9999: return "background-color:#00ff8820;color:#00ff88;font-weight:bold"
        if val >= 0.999:  return "background-color:#00d4ff20;color:#00d4ff;font-weight:bold"
        if val >= 0.998:  return "background-color:#fbbf2420;color:#fbbf24"
        if val >= 0.99:   return "background-color:#f9731620;color:#f97316"
        return "background-color:#ef444420;color:#ef4444"

    styled = (df_models[["Rank","model","Tier","r2","mae","rmse","mape","time"]]
              .rename(columns={"model":"Model","r2":"R²","mae":"MAE","rmse":"RMSE","mape":"MAPE%","time":"Time(s)"})
              .style
              .applymap(color_r2, subset=["R²"])
              .set_properties(**{"background-color":"#0d1428","color":"#e2e8f0","border":"1px solid #1e2a45"})
              .format({"R²":"{:.6f}","MAE":"{:.2f}","RMSE":"{:.2f}","MAPE%":"{:.4f}","Time(s)":"{:.2f}"})
             )
    st.dataframe(styled, use_container_width=True, height=370)

    col_a, col_b = st.columns(2)

    # ── R² Bar Chart ──────────────────────────────────────────────────────────
    with col_a:
        st.markdown("### R² Score Comparison")
        names = [m["model"] for m in ALL_MODELS]
        r2s   = [m["r2"]   for m in ALL_MODELS]
        bar_colors = [COLORS["GREEN"] if v>=0.9999 else COLORS["CYAN"] if v>=0.999
                      else COLORS["YELLOW"] if v>=0.998 else COLORS["ORANGE"] if v>=0.99
                      else COLORS["RED"] for v in r2s]
        fig = go.Figure(go.Bar(
            x=[n.split()[0] for n in names], y=r2s,
            marker_color=bar_colors, text=[f"{v:.4f}" for v in r2s],
            textposition="outside", textfont=dict(size=9),
        ))
        # Apply base layout, then override y-axis range separately to avoid duplicate kwargs
        fig.update_layout(**pgo(), title="R² Score — All 9 Models", height=320)
        fig.update_yaxes(range=[0.97, 1.002])
        st.plotly_chart(fig, use_container_width=True)

    # ── MAE Bar Chart ─────────────────────────────────────────────────────────
    with col_b:
        st.markdown("### MAE Comparison (lower = better)")
        maes = [m["mae"] for m in ALL_MODELS]
        fig2 = go.Figure(go.Bar(
            x=[n.split()[0] for n in names], y=maes,
            marker_color=[COLORS["GREEN"] if v==0 else COLORS["CYAN"] if v<50
                          else COLORS["YELLOW"] if v<200 else COLORS["ORANGE"] if v<400
                          else COLORS["RED"] for v in maes],
            text=[f"{v:.2f}" for v in maes], textposition="outside", textfont=dict(size=9),
        ))
        fig2.update_layout(**pgo(), title="MAE (kWh) — All 9 Models", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Feature Importance ────────────────────────────────────────────────────
    st.markdown("### Feature Importance — Random Forest vs Gradient Boosting")
    col_fi1, col_fi2 = st.columns(2)
    feats   = list(FI.keys())
    rf_vals = [FI[f]["rf"] for f in feats]
    gb_vals = [FI[f]["gb"] for f in feats]
    fi_clrs = [COLORS["RED"],COLORS["ORANGE"],COLORS["YELLOW"],COLORS["CYAN"],
               COLORS["PURPLE"],COLORS["GREEN"],COLORS["MUTED"]]

    with col_fi1:
        fig_fi1 = go.Figure(go.Bar(
            y=feats, x=rf_vals, orientation="h",
            marker_color=fi_clrs, text=[f"{v:.2f}%" for v in rf_vals],
            textposition="outside",
        ))
        fig_fi1.update_layout(**pgo(), title="Random Forest Importance", height=300)
        fig_fi1.update_xaxes(range=[0, 85])
        st.plotly_chart(fig_fi1, use_container_width=True)

    with col_fi2:
        fig_fi2 = go.Figure(go.Bar(
            y=feats, x=gb_vals, orientation="h",
            marker_color=fi_clrs, text=[f"{v:.2f}%" for v in gb_vals],
            textposition="outside",
        ))
        fig_fi2.update_layout(**pgo(), title="Gradient Boosting Importance", height=300)
        fig_fi2.update_xaxes(range=[0, 85])
        st.plotly_chart(fig_fi2, use_container_width=True)

    # ── Actual vs Predicted + CV ──────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("### Actual vs Predicted (15 Test Points)")
        errors   = [abs(a-p) for a,p in zip(SAMPLE_ACT, SAMPLE_PRED)]
        dot_clrs = [COLORS["GREEN"] if e<100 else COLORS["YELLOW"] if e<500 else COLORS["RED"] for e in errors]
        mn, mx   = min(SAMPLE_ACT)-500, max(SAMPLE_ACT)+500
        fig_sc   = go.Figure()
        fig_sc.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
                                     line=dict(color=COLORS["BORDER"],dash="dash"), name="Perfect fit"))
        fig_sc.add_trace(go.Scatter(x=SAMPLE_ACT, y=SAMPLE_PRED, mode="markers",
                                     marker=dict(color=dot_clrs, size=10),
                                     text=[f"Err:{e:.1f}" for e in errors], name="Predictions"))
        fig_sc.update_layout(**pgo(), title="Actual vs Predicted kWh",
                              xaxis_title="Actual kWh", yaxis_title="Predicted kWh", height=300)
        st.plotly_chart(fig_sc, use_container_width=True)

    with col_d:
        st.markdown("### 5-Fold Cross-Validation R²")
        cv_vals = M["cv_r2_folds"]
        fig_cv  = go.Figure(go.Bar(
            x=[f"Fold {i+1}" for i in range(len(cv_vals))], y=cv_vals,
            marker_color=COLORS["GREEN"], text=[f"{v:.6f}" for v in cv_vals],
            textposition="outside", textfont=dict(size=9),
        ))
        fig_cv.add_hline(y=np.mean(cv_vals), line_dash="dash",
                         line_color=COLORS["CYAN"],
                         annotation_text=f"Mean: {np.mean(cv_vals):.6f}")
        fig_cv.update_layout(**pgo(), title="5-Fold CV R² Scores", height=300)
        fig_cv.update_yaxes(range=[min(cv_vals)-0.0002, 1.0002])
        st.plotly_chart(fig_cv, use_container_width=True)

    # ── Model Coefficients ────────────────────────────────────────────────────
    st.markdown("### Model Coefficients (Learned Weights)")
    coef_names = [k for k in COEF if k != "intercept"]
    coef_vals  = [COEF[k] for k in coef_names]
    fig_coef   = go.Figure(go.Bar(
        x=coef_names, y=coef_vals,
        marker_color=[COLORS["GREEN"] if v>0 else COLORS["RED"] for v in coef_vals],
        text=[f"{v:.4f}" for v in coef_vals], textposition="outside",
    ))
    fig_coef.add_hline(y=0, line_color=COLORS["MUTED"], line_width=1)
    fig_coef.update_layout(**pgo(), title=f"Linear Regression Coefficients  |  Intercept = {COEF['intercept']:.4f}", height=280)
    st.plotly_chart(fig_coef, use_container_width=True)

    st.markdown(f"""
    <div class="custom-green">
      💡 <strong>Key Insight:</strong> <code>employees</code> (73.6%) and <code>production_capacity</code> (25.78%)
      together explain 99.38% of electricity consumption variance — which is why Linear Regression achieves a perfect
      R² = 1.000000 with MAE = 0.00 kWh. Temperature, humidity, region and industry contribute less than 1%.
    </div>
    """, unsafe_allow_html=True)

    import streamlit as st
import pyttsx3

st.title("🗣️ Highlight & Speak / Explain")

# Example text
text = """
IEIP is a platform to analyze electricity consumption data in India.
Linear Regression achieved a perfect R² score of 1.0 with zero MAE.
"""

st.markdown("### Select a sentence from the text below:")
st.text_area("Text:", text, height=120)

# User input (selected sentence)
selected = st.text_input("Paste your selected sentence here:")

if st.button("🔊 Speak"):
    if selected.strip():
        engine = pyttsx3.init()
        engine.say(selected)
        engine.runAndWait()
    else:
        st.warning("Please enter or paste a sentence to speak.")

if st.button("💡 Explain"):
    if selected.strip():
        # Dummy explanation logic
        explanation = f"This sentence means: [Explanation of '{selected}']"
        st.info(explanation)
    else:
        st.warning("Please enter or paste a sentence to explain.")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — DATASET & STATES
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📊 Dataset & State-wise Analysis")

    d1,d2,d3,d4 = st.columns(4)
    d1.metric("Total Records",  "100,000", "industrial units")
    d2.metric("States Covered", "10",      "across India")
    d3.metric("Train Split",    "80,000",  "80% of data")
    d4.metric("Test Split",     "20,000",  "20% of data")

    col_s1, col_s2 = st.columns([1.2, 1])

    with col_s1:
        st.markdown("### State-wise Consumption & Grid Status")
        df_states = pd.DataFrame(STATES)

        def status_color(val):
            if val == "CRITICAL": return "background-color:#ef444425;color:#ef4444;font-weight:bold"
            if val == "WATCH":    return "background-color:#fbbf2425;color:#fbbf24;font-weight:bold"
            return "background-color:#00ff8825;color:#00ff88;font-weight:bold"

        styled_s = (df_states.rename(columns={"region":"State","avg_c":"Avg kWh","avg_r":"Renewable",
                                               "employees":"Employees","anomalies":"Anomalies",
                                               "shortage":"Shortage Rate","status":"Status"})
                    .style
                    .applymap(status_color, subset=["Status"])
                    .set_properties(**{"background-color":"#0d1428","color":"#e2e8f0","border":"1px solid #1e2a45"})
                    .format({"Avg kWh":"{:,}","Renewable":"{:,}","Employees":"{:,}","Anomalies":"{:,}","Shortage Rate":"{:.2%}"})
                   )
        st.dataframe(styled_s, use_container_width=True, height=390)

    with col_s2:
        st.markdown("### State Grid Status")
        status_counts = pd.DataFrame(STATES)["status"].value_counts().reset_index()
        status_counts.columns = ["Status","Count"]
        fig_pie = go.Figure(go.Pie(
            labels=status_counts["Status"], values=status_counts["Count"],
            marker=dict(colors=[COLORS["RED"],COLORS["YELLOW"],COLORS["GREEN"]]),
            hole=0.5, textfont=dict(size=12),
        ))
        fig_pie.update_layout(**pgo(), title="Grid Status Distribution", height=260)
        st.plotly_chart(fig_pie, use_container_width=True)

        # Anomalies by state
        st.markdown("### Anomaly Count by State")
        fig_an = go.Figure(go.Bar(
            y=[s["region"] for s in STATES],
            x=[s["anomalies"] for s in STATES],
            orientation="h",
            marker_color=[COLORS["RED"] if s["status"]=="CRITICAL" else COLORS["YELLOW"] if s["status"]=="WATCH" else COLORS["GREEN"] for s in STATES],
        ))
        fig_an.update_layout(**pgo(), title="Anomalies Detected per State", height=300,
                              xaxis_title="Count")
        st.plotly_chart(fig_an, use_container_width=True)

    # ── Consumption + Renewable charts ───────────────────────────────────────
    col_s3, col_s4 = st.columns(2)

    with col_s3:
        st.markdown("### Avg Consumption by State")
        fig_sc2 = go.Figure(go.Bar(
            x=[s["region"] for s in STATES],
            y=[s["avg_c"] for s in STATES],
            marker_color=[COLORS["RED"] if s["status"]=="CRITICAL" else COLORS["YELLOW"] if s["status"]=="WATCH" else COLORS["GREEN"] for s in STATES],
            text=[f"{s['avg_c']:,}" for s in STATES], textposition="outside",
        ))
        fig_sc2.add_hline(y=np.mean([s["avg_c"] for s in STATES]),
                          line_dash="dash", line_color=COLORS["CYAN"],
                          annotation_text="National avg")
        fig_sc2.update_layout(**pgo(), title="Avg kWh per Industrial Unit", height=320)
        fig_sc2.update_yaxes(range=[15600,16050])
        st.plotly_chart(fig_sc2, use_container_width=True)

    with col_s4:
        st.markdown("### Avg Renewable Supply by State")
        fig_rn = go.Figure(go.Bar(
            x=[s["region"] for s in STATES],
            y=[s["avg_r"] for s in STATES],
            marker_color=COLORS["GREEN"],
            text=[f"{s['avg_r']:,}" for s in STATES], textposition="outside",
        ))
        fig_rn.update_layout(**pgo(), title="Avg Renewable Supply (MW)", height=320)
        fig_rn.update_yaxes(range=[5180,5280])
        st.plotly_chart(fig_rn, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — INDUSTRY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🏭 Industry Analysis")

    col_i1, col_i2 = st.columns(2)

    with col_i1:
        st.markdown("### Avg Consumption by Industry")
        fig_ic = go.Figure(go.Bar(
            y=[i["industry"] for i in INDS],
            x=[i["avg_c"]    for i in INDS],
            orientation="h",
            marker=dict(
                color=[i["avg_c"] for i in INDS],
                colorscale=[[0,"#00d4ff"],[0.5,"#a78bfa"],[1,"#ef4444"]],
                showscale=True,
            ),
            text=[f"{i['avg_c']:,}" for i in INDS], textposition="outside",
        ))
        fig_ic.update_layout(**pgo(), title="Avg kWh per Unit", xaxis_title="kWh", height=380)
        fig_ic.update_xaxes(range=[15600,15950])
        st.plotly_chart(fig_ic, use_container_width=True)

    with col_i2:
        st.markdown("### Renewable Energy % by Industry")
        renew_colors = [COLORS["GREEN"] if i["renew_pct"]>=60 else COLORS["CYAN"] if i["renew_pct"]>=45
                        else COLORS["YELLOW"] if i["renew_pct"]>=35 else COLORS["ORANGE"] for i in INDS]
        fig_rp = go.Figure(go.Bar(
            y=[i["industry"]   for i in INDS],
            x=[i["renew_pct"]  for i in INDS],
            orientation="h",
            marker_color=renew_colors,
            text=[f"{i['renew_pct']}%" for i in INDS], textposition="outside",
        ))
        fig_rp.update_layout(**pgo(), title="Renewable %", xaxis_title="%",
                             height=380)
        st.plotly_chart(fig_rp, use_container_width=True)

    # ── Full industry table ───────────────────────────────────────────────────
    st.markdown("### Full Industry Dataset")
    df_inds = pd.DataFrame(INDS).rename(columns={
        "industry":"Industry","avg_c":"Avg kWh","renew_pct":"Renewable %","shortage":"Shortage Rate"})
    st.dataframe(
        df_inds.style
        .background_gradient(subset=["Avg kWh"], cmap="Blues")
        .background_gradient(subset=["Renewable %"], cmap="Greens")
        .set_properties(**{"background-color":"#0d1428","color":"#e2e8f0"})
        .format({"Avg kWh":"{:,}","Renewable %":"{}%","Shortage Rate":"{:.2%}"}),
        use_container_width=True, height=380,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — ANOMALIES & CLUSTERS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔍 Anomaly Detection & K-Means Clustering")

    a1,a2,a3 = st.columns(3)
    a1.metric("Total Anomalies",    f"{M['n_anomalies']:,}", f"{M['anomaly_pct']}% of dataset")
    a2.metric("Detection Method",   "Isolation Forest",     "contamination=5%")
    a3.metric("K-Means Clusters",   "4 clusters",          "100,000 units segmented")

    col_an1, col_an2 = st.columns(2)

    with col_an1:
        st.markdown("### Anomaly Records — Isolation Forest")
        an_colors_map = {"Extreme High":COLORS["RED"],"Low Renewable":COLORS["ORANGE"],
                         "Supply Gap":COLORS["YELLOW"],"Outlier Low":COLORS["PURPLE"]}
        fig_an2 = go.Figure(go.Bar(
            x=[f"{a['region'][:8]}\n{a['industry'][:8]}" for a in ANOMALIES],
            y=[a["consumption"] for a in ANOMALIES],
            marker_color=[an_colors_map[a["type"]] for a in ANOMALIES],
            text=[a["type"] for a in ANOMALIES], textposition="outside",
        ))
        fig_an2.add_hline(y=15800, line_dash="dash", line_color=COLORS["CYAN"],
                          annotation_text="Normal avg")
        fig_an2.update_layout(**pgo(), title="Anomaly Consumption Levels (kWh)",
                              yaxis_title="kWh", height=320)
        st.plotly_chart(fig_an2, use_container_width=True)

        st.markdown("### Anomaly Detail Table")
        df_an = pd.DataFrame(ANOMALIES)
        st.dataframe(
            df_an.style
            .applymap(lambda v: f"color:{an_colors_map.get(v,'#e2e8f0')};font-weight:bold" if v in an_colors_map else "", subset=["type"])
            .set_properties(**{"background-color":"#0d1428","color":"#e2e8f0","border":"1px solid #1e2a45"})
            .format({"consumption":"{:,}","employees":"{:,}","renewable":"{:,}"}),
            use_container_width=True, height=280,
        )

    with col_an2:
        st.markdown("### K-Means Clusters (k=4)")
        clust_colors = [COLORS["GREEN"],COLORS["RED"],COLORS["ORANGE"],COLORS["CYAN"]]
        fig_cl = go.Figure(go.Pie(
            labels=[f"C{c['id']}: {c['label']}" for c in CLUSTERS],
            values=[c["size"] for c in CLUSTERS],
            marker=dict(colors=clust_colors),
            hole=0.45,
            textinfo="label+percent",
        ))
        fig_cl.update_layout(**pgo(), title="Cluster Size Distribution", height=310)
        st.plotly_chart(fig_cl, use_container_width=True)

        st.markdown("### Cluster Stats")
        for c, col in zip(CLUSTERS, clust_colors):
            st.markdown(f"""
            <div style="background:{col}12;border:1px solid {col}30;border-left:4px solid {col};
                        border-radius:6px;padding:10px 14px;margin:6px 0;display:flex;justify-content:space-between;align-items:center;">
              <div>
                <div style="color:{col};font-weight:800;font-size:12px;">C{c['id']}: {c['label']}</div>
                <div style="color:#4a5580;font-size:10px;">Top: {c['top_ind']} · {c['size']:,} units</div>
              </div>
              <div style="text-align:right;">
                <div style="color:#e2e8f0;font-family:'JetBrains Mono',monospace;font-size:16px;font-weight:800;">{c['avg_kwh']:,}</div>
                <div style="color:#4a5580;font-size:9px;">avg kWh</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Cluster avg consumption bar
        fig_cv2 = go.Figure(go.Bar(
            x=[f"C{c['id']}: {c['label']}" for c in CLUSTERS],
            y=[c["avg_kwh"] for c in CLUSTERS],
            marker_color=clust_colors,
            text=[f"{c['avg_kwh']:,}" for c in CLUSTERS],
            textposition="outside",
        ))
        fig_cv2.update_layout(**pgo(), title="Avg kWh by Cluster", height=260)
        fig_cv2.update_yaxes(range=[15400,16100])
        st.plotly_chart(fig_cv2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — ENERGY GRID
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("## 🌿 India Energy Grid (2019–2024)")

    e1,e2,e3,e4 = st.columns(4)
    e1.metric("Clean Cap 2024",  "689,637 MW",   "↑40% from 2019")
    e2.metric("Generation 2024", "1.82M GWh",    "↑35% from 2019")
    e3.metric("CO₂ Emissions",   "1.12M kt",     "↑31% from 2019")
    e4.metric("Fossil Cap 2024", "258,000 MW",   "↑12% from 2019")

    # ── Yearly trends ─────────────────────────────────────────────────────────
    years = YEARLY["years"]
    col_y1, col_y2 = st.columns(2)

    with col_y1:
        st.markdown("### Clean vs Fossil Capacity Growth")
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Scatter(x=years, y=YEARLY["clean_cap"], name="Clean Capacity",
                                     line=dict(color=COLORS["GREEN"],width=3), mode="lines+markers"))
        fig_cf.add_trace(go.Scatter(x=years, y=YEARLY["fossil_cap"], name="Fossil Capacity",
                                     line=dict(color=COLORS["ORANGE"],width=3), mode="lines+markers"))
        fig_cf.update_layout(**pgo(), title="Capacity (MW) 2019–2024",
                             xaxis_title="Year", yaxis_title="MW", height=300, showlegend=True,
                             legend=dict(bgcolor="#0d1428", bordercolor="#1e2a45"))
        st.plotly_chart(fig_cf, use_container_width=True)

    with col_y2:
        st.markdown("### CO₂ Emissions Trend")
        fig_em = go.Figure(go.Scatter(
            x=years, y=YEARLY["emissions"], fill="tozeroy",
            line=dict(color=COLORS["RED"], width=3), mode="lines+markers",
            fillcolor="rgba(239, 68, 68, 0.12)",
        ))
        fig_em.update_layout(**pgo(), title="CO₂ Emissions (kt) 2019–2024",
                              xaxis_title="Year", yaxis_title="kt", height=300)
        st.plotly_chart(fig_em, use_container_width=True)

    col_y3, col_y4 = st.columns(2)
    with col_y3:
        st.markdown("### Total Generation Trend")
        fig_gen = go.Figure(go.Scatter(
            x=years, y=YEARLY["generation"], fill="tozeroy",
            line=dict(color=COLORS["CYAN"], width=3), mode="lines+markers",
            fillcolor="rgba(0, 212, 255, 0.10)",
        ))
        fig_gen.update_layout(**pgo(), title="Electricity Generation (GWh)",
                              xaxis_title="Year", yaxis_title="GWh", height=300)
        st.plotly_chart(fig_gen, use_container_width=True)

    with col_y4:
        st.markdown("### All Trends Normalised")
        fig_all = go.Figure()
        for key, label, color in [("clean_cap","Clean Cap",COLORS["GREEN"]),
                                    ("fossil_cap","Fossil Cap",COLORS["ORANGE"]),
                                    ("emissions","Emissions",COLORS["RED"]),
                                    ("generation","Generation",COLORS["CYAN"])]:
            vals = YEARLY[key]
            norm = [v / vals[0] * 100 for v in vals]
            fig_all.add_trace(go.Scatter(x=years, y=norm, name=label,
                                          line=dict(color=color, width=2), mode="lines+markers"))
        fig_all.add_hline(y=100, line_dash="dot", line_color=COLORS["MUTED"])
        fig_all.update_layout(**pgo(), title="Indexed Growth (2019=100)",
                              xaxis_title="Year", yaxis_title="Index", height=300,
                              showlegend=True, legend=dict(bgcolor="#0d1428", bordercolor="#1e2a45"))
        st.plotly_chart(fig_all, use_container_width=True)

    # ── Renewables ────────────────────────────────────────────────────────────
    st.markdown("### Renewable Energy Generation by State")
    ren_tab = st.radio("Select Source:", ["Solar", "Wind", "Hydro"], horizontal=True)
    ren_color = {"Solar":COLORS["YELLOW"],"Wind":COLORS["CYAN"],"Hydro":COLORS["PURPLE"]}
    ren_data  = RENEWABLES[ren_tab]
    fig_ren   = go.Figure(go.Bar(
        y=[r[0] for r in ren_data], x=[r[1] for r in ren_data],
        orientation="h",
        marker_color=ren_color[ren_tab],
        text=[f"{r[1]:,} GWh" for r in ren_data], textposition="outside",
    ))
    fig_ren.update_layout(**pgo(), title=f"{ren_tab} Generation by State (GWh)",
                          xaxis_title="GWh", height=280)
    st.plotly_chart(fig_ren, use_container_width=True)

# ─────────────────────────────────────────────────────────────
#  TAB 9
# ─────────────────────────────────────────────────────────────
best_tab, = st.tabs(["🏆 Best Insights"])  # comma is important to unpack the single tab

with best_tab:
    st.markdown("## 🏆 Top Model & Key Insights")
    
    # Show only the best model info
    st.metric("Best Model", "Linear Regression")
    st.metric("R² Score", f"{M['r2']:.6f}", "Perfect fit")
    st.metric("MAE (kWh)", f"{M['mae']:.4f}", "Zero error")
    
    # Optional: small chart for actual vs predicted
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=SAMPLE_ACT, y=SAMPLE_PRED, mode="markers",
        marker=dict(color="#00ff88", size=10),
        name="Predictions"
    ))
    fig.add_trace(go.Scatter(
        x=[min(SAMPLE_ACT), max(SAMPLE_ACT)],
        y=[min(SAMPLE_ACT), max(SAMPLE_ACT)],
        mode="lines",
        line=dict(color="#4a5580", dash="dash"),
        name="Perfect Fit"
    ))
    fig.update_layout(
        title="Actual vs Predicted kWh",
        xaxis_title="Actual",
        yaxis_title="Predicted",
        paper_bgcolor="#0d1428",
        plot_bgcolor="#0d1428",
        font=dict(color="#e2e8f0")
    )
    st.plotly_chart(fig, use_container_width=True)
# ══════════════════════════════════════════════════════════════════════════════
#  TAB 7 — PREDICTIVE INSIGHTS / FORECASTING
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown("## 🔮 Predictive Insights & Forecasting")
    # your forecasting code here...
    # Yearly Forecast (Linear Projection Example)
    future_years = [2025, 2026, 2027, 2028, 2029]
    last_gen = YEARLY["generation"][-1]
    growth_rate = 0.05  # 5% yearly growth for projection
    forecast_gen = [int(last_gen * ((1 + growth_rate) ** i)) for i in range(1, len(future_years)+1)]

    # Line chart: Historical + Forecast
    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(
        x=YEARLY["years"], y=YEARLY["generation"],
        mode="lines+markers", name="Historical Generation",
        line=dict(color=COLORS["CYAN"], width=3),
        marker=dict(size=8)
    ))
    fig_forecast.add_trace(go.Scatter(
        x=future_years, y=forecast_gen,
        mode="lines+markers", name="Forecasted Generation",
        line=dict(color=COLORS["GREEN"], width=3, dash="dot"),
        marker=dict(size=8)
    ))
    fig_forecast.update_layout(**pgo(), title="Electricity Generation Forecast (kWh)", height=400)
    st.plotly_chart(fig_forecast, use_container_width=True)

    # Metrics cards for forecast
    st.markdown("### Forecast Summary")
    f1, f2, f3 = st.columns(3)
    f1.metric("2025 Forecast", f"{forecast_gen[0]:,} kWh", f"{growth_rate*100:.1f}% YoY")
    f2.metric("2027 Forecast", f"{forecast_gen[2]:,} kWh", f"{growth_rate*100:.1f}% YoY")
    f3.metric("2029 Forecast", f"{forecast_gen[4]:,} kWh", f"{growth_rate*100:.1f}% YoY")

    st.markdown("""
    <div class="custom-info">
      💡 <strong>Insight:</strong> Maintaining 5% annual growth in generation can help meet increasing industrial demand.
      Integration of renewable energy further reduces grid shortages.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 8 — INTERACTIVE MAP / GEO ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab8:
    st.markdown("## 🗺️ Geographic Energy Analysis")
    # your map code here...

    # Example: state-wise map (use ISO-3166 state codes or names for Plotly)
    # For simplicity, we'll use state names and avg consumption
    df_map = pd.DataFrame(STATES).rename(columns={"region":"State","avg_c":"Avg_Consumption","avg_r":"Renewable"})

    st.markdown("### Avg Consumption by State (Choropleth)")
    fig_map = px.choropleth(
        df_map,
        locations="State",
        locationmode="country names",  # assuming India state names match Plotly names
        color="Avg_Consumption",
        color_continuous_scale="Viridis",
        hover_data=["State", "Avg_Consumption", "Renewable"],
        labels={"Avg_Consumption":"kWh"},
    )
    fig_map.update_layout(**pgo(), title="State-wise Avg Electricity Consumption", height=450)
    st.plotly_chart(fig_map, use_container_width=True)

    # Overlay anomalies on map (markers)
    st.markdown("### Energy Anomalies by State")
    df_anom = pd.DataFrame(ANOMALIES)
    fig_anom = px.scatter_geo(
        df_anom,
        locations="region",
        locationmode="country names",
        color="type",
        size="consumption",
        hover_name="industry",
        hover_data=["consumption","renewable","employees"],
        projection="natural earth",
    )
    fig_anom.update_layout(**pgo(), title="Anomalies Detected per State & Industry", height=450)
    st.plotly_chart(fig_anom, use_container_width=True)

    st.markdown("""
    <div class="custom-info">
      💡 <strong>Tip:</strong> Use the map to quickly identify states or industries with high consumption,
      renewable deficits, or extreme anomalies. Interactive hover reveals detailed metrics.
    </div>
    """, unsafe_allow_html=True)
# ══════════════════════════════════════════════════════════════════════════════
#  TAB 6 — LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("## 🎯 Live Electricity Consumption Predictor")
    st.markdown("""
    <div class="custom-info">
      Uses the <strong>Linear Regression model (R²=1.000)</strong> loaded from
      <code>ieip_bundle.pkl</code> to predict electricity consumption in real-time.
      All models, encoders, and scalers are loaded from the single bundle file.
    </div>
    """, unsafe_allow_html=True)

    col_inp, col_res = st.columns([1, 1.2])

    with col_inp:
        st.markdown("### Input Parameters")
        region   = st.selectbox("Region / State", REGIONS)
        industry = st.selectbox("Industry Type",  INDUSTRIES)
        emp      = st.number_input("Number of Employees", min_value=100, max_value=10000, value=2500, step=100)
        cap      = st.number_input("Production Capacity",  min_value=1000, max_value=50000, value=12000, step=500)
        temp     = st.slider("Temperature (°C)", 20, 45, 32)
        humidity = st.slider("Humidity (%)",     20, 90, 60)
        renew    = st.number_input("Renewable Supply (MW)", min_value=0, max_value=15000, value=4500, step=100)

        predict_btn = st.button("⚡ PREDICT NOW", use_container_width=True,
                                type="primary")

    with col_res:
        st.markdown("### Prediction Results")

        if predict_btn or True:   # show on load too
            # Encode inputs using bundle encoders
            r_val  = r_enc.get(region,   t_mean)
            i_val  = i_enc.get(industry, t_mean)

            # Build a feature row matching the trained model's feature order
            row = {feat: 0.0 for feat in FEATURES}

            def set_feat(name, value):
                if name in row:
                    row[name] = value

            # Map user inputs into any matching feature names
            set_feat("region", r_val)
            set_feat("region_encoded", r_val)
            set_feat("region_target", r_val)
            set_feat("industry_type", i_val)
            set_feat("industry", i_val)
            set_feat("industry_encoded", i_val)
            set_feat("employees", emp)
            set_feat("n_employees", emp)
            set_feat("production_capacity", cap)
            set_feat("capacity", cap)
            set_feat("temperature", temp)
            set_feat("temp", temp)
            set_feat("humidity", humidity)
            set_feat("renewable_supply", renew)
            set_feat("renewable", renew)

            X_input = pd.DataFrame([row])[FEATURES]

            # Predict using the full feature vector so shapes match training
            pred_kwh  = lr.predict(X_input)[0]
            risk_prob = gbc.predict_proba(X_input)[0][1]
            X_scaled  = scaler.transform(X_input)
            cluster   = int(km.predict(X_scaled)[0])
            anomaly   = iso.predict(X_scaled)[0]

            risk_label = "🔴 HIGH RISK"   if risk_prob > 0.5 else "🟡 MEDIUM" if risk_prob > 0.25 else "🟢 LOW RISK"
            anom_label = "⚠️ ANOMALY"     if anomaly == -1  else "✅ NORMAL"
            clust_info = CLUSTERS[cluster]
            ind_renew_pct = next((i["renew_pct"] for i in INDS if i["industry"]==industry), 35)
            renew_cover = round(pred_kwh * ind_renew_pct / 100)
            grid_load   = round(pred_kwh - renew_cover)

            # KPI results
            r1,r2_col = st.columns(2)
            r1.metric("Predicted kWh",   f"{pred_kwh:,.1f}", "Linear Regression")
            r2_col.metric("Grid Load",   f"{grid_load:,}",   "after renewable offset")
            r3,r4 = st.columns(2)
            r3.metric("Shortage Risk",   risk_label,          f"{risk_prob*100:.1f}% probability")
            r4.metric("Anomaly Status",  anom_label,          "Isolation Forest")

            # Cluster assignment
            st.markdown(f"""
            <div style="background:{['#00ff88','#ef4444','#f97316','#00d4ff'][cluster]}12;
                        border:1px solid {['#00ff88','#ef4444','#f97316','#00d4ff'][cluster]}35;
                        border-radius:8px;padding:14px 16px;margin:10px 0;">
              <div style="font-size:10px;color:#4a5580;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:4px;">Cluster Assignment</div>
              <div style="font-size:16px;font-weight:800;color:{['#00ff88','#ef4444','#f97316','#00d4ff'][cluster]};">
                C{cluster}: {clust_info['label']}
              </div>
              <div style="font-size:11px;color:#4a5580;">Top Industry: {clust_info['top_ind']} · Avg: {clust_info['avg_kwh']:,} kWh</div>
            </div>
            """, unsafe_allow_html=True)

            # Breakdown gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred_kwh,
                delta={"reference": 15800, "valueformat": ".0f"},
                title={"text": "Predicted kWh vs National Avg (15,800)"},
                gauge={
                    "axis": {"range": [0, 35000], "tickcolor": COLORS["MUTED"]},
                    "bar":  {"color": COLORS["CYAN"]},
                    "bgcolor": COLORS["PANEL"],
                    "bordercolor": COLORS["BORDER"],
                    "steps": [
                        {"range": [0, 10000],  "color": "rgba(0, 255, 136, 0.10)"},
                        {"range": [10000, 22000], "color": "rgba(251, 191, 36, 0.10)"},
                        {"range": [22000, 35000], "color": "rgba(239, 68, 68, 0.10)"},
                    ],
                    "threshold": {"line":{"color":COLORS["RED"],"width":3}, "value":22000},
                },
                number={"font":{"color":COLORS["CYAN"],"size":36}},
            ))
            fig_gauge.update_layout(paper_bgcolor=COLORS["PANEL"], font_color="#e2e8f0",
                                    height=260, margin=dict(l=20,r=20,t=40,b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Energy breakdown bar
            fig_bar = go.Figure(go.Bar(
                x=["Predicted kWh", "Renewable Cover", "Grid Load"],
                y=[pred_kwh, renew_cover, grid_load],
                marker_color=[COLORS["CYAN"], COLORS["GREEN"], COLORS["ORANGE"]],
                text=[f"{v:,.0f}" for v in [pred_kwh, renew_cover, grid_load]],
                textposition="outside",
            ))
            fig_bar.update_layout(**pgo(), title="Energy Breakdown", height=250)
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── Formula explanation ───────────────────────────────────────────────────
    st.markdown("### How the Model Predicts")
    st.markdown(f"""
    <div class="custom-info">
      <strong>Linear Regression Formula</strong><br>
      <code style="color:#00d4ff;">
        kWh = {COEF.get('intercept',0):.2f}
            + {COEF.get('employees',4.12):.4f} × employees
            + {COEF.get('production_capacity',0.623):.4f} × production_capacity
            + region_factor + industry_factor + ...
      </code><br><br>
      The model achieves <strong style="color:#00ff88;">R² = 1.000000</strong> because
      <code>employees</code> (73.6%) and <code>production_capacity</code> (25.78%) together
      explain 99.38% of all variance in the 100,000-record dataset.
    </div>
    """, unsafe_allow_html=True)

    # ── Batch prediction table ────────────────────────────────────────────────
    st.markdown("### Sample Predictions from Test Set (15 Points)")
    df_pred = pd.DataFrame({
        "Point": range(1, 16),
        "Actual kWh":    [round(v) for v in SAMPLE_ACT],
        "Predicted kWh": [round(v) for v in SAMPLE_PRED],
        "Error":         [round(abs(a-p),2) for a,p in zip(SAMPLE_ACT,SAMPLE_PRED)],
    })
    st.dataframe(
        df_pred.style
        .applymap(lambda v: f"color:#00ff88;font-weight:bold" if isinstance(v,(int,float)) and v==0.0 else
                            f"color:#fbbf24" if isinstance(v,(int,float)) and 0<v<200 else
                            f"color:#ef4444" if isinstance(v,(int,float)) and v>=200 else "",
                  subset=["Error"])
        .set_properties(**{"background-color":"#0d1428","color":"#e2e8f0","border":"1px solid #1e2a45"})
        .format({"Actual kWh":"{:,}","Predicted kWh":"{:,}","Error":"{:.2f}"}),
        use_container_width=True, height=320,
    )
