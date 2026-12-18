import gzip
import hashlib
import html
import json
import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------
# Shopper Spectrum: E-Commerce Customer Segmentation &
# Collaborative Filtering Product Recommendation App
# Visual style: dark console — flat panels, hairline borders,
# square corners, monochrome charts with one mint accent.
# ---------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum | Retail Intelligence",
    page_icon="▦",
    layout="wide",
    initial_sidebar_state="auto",
)

BG, PANEL, PANEL_2 = "#0a0a0b", "#141417", "#1b1b20"
LINE, TEXT, MUTED, FAINT = "#26262b", "#e7e7ea", "#8b8b94", "#55555d"
MINT, RED = "#5ee0c0", "#ef4444"

SEGMENT_COLORS = {
    "High-Value": MINT,
    "Regular": TEXT,
    "Occasional": "#6b6b74",
    "At-Risk": RED,
}
SEGMENT_ORDER = ["High-Value", "Regular", "Occasional", "At-Risk"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stMarkdown, p, span, label, input, textarea, button, div {{
    font-family: 'Inter', system-ui, sans-serif;
}}
header[data-testid="stHeader"] {{ background: {BG}; }}
.stMainBlockContainer {{ padding-top: 1.2rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 0.4rem; }}

/* ---------- top bar ---------- */
.topbar {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem 1.2rem;
    border-bottom: 1px solid {LINE}; padding: 0 0 0.9rem 0; margin-bottom: 1.6rem;
    color: {TEXT}; font-size: 0.92rem;
}}
.crumbs {{ display: flex; align-items: center; gap: 0.7rem; flex-wrap: wrap; }}
.crumbs .sep {{ color: {FAINT}; }}
.crumbs .item {{ display: inline-flex; align-items: center; gap: 0.5rem; }}
.topbar .meta {{ color: {MUTED}; font-size: 0.85rem; display: flex; gap: 1.4rem; flex-wrap: wrap; }}
.dot {{ display: inline-block; width: 7px; height: 7px; background: {MINT}; margin-right: 0.45rem; }}

/* ---------- sidebar brand + nav ---------- */
.brand {{ display: flex; align-items: center; gap: 0.7rem; font-size: 1.02rem; color: {TEXT};
         padding: 0.2rem 0 1.1rem 0; border-bottom: 1px solid {LINE}; margin-bottom: 0.6rem; }}
.nav-label {{ color: {FAINT}; font-size: 0.72rem; letter-spacing: 0.09em; text-transform: uppercase;
             margin: 1.1rem 0 0.35rem 0.2rem; }}
[data-testid="stSidebar"] .stButton {{ margin-bottom: -0.55rem; }}
[data-testid="stSidebar"] .stButton button {{
    width: 100%; justify-content: flex-start; text-align: left;
    border: none; background: transparent; color: {TEXT};
    padding: 0.5rem 0.75rem; font-weight: 400; min-height: 0;
}}
[data-testid="stSidebar"] .stButton button:hover {{ background: {PANEL_2}; color: {TEXT}; }}
[data-testid="stSidebar"] .stButton button[kind="primary"],
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover {{
    background: {TEXT}; color: #0a0a0b; font-weight: 500;
}}
[data-testid="stSidebar"] .stButton button p {{ font-size: 0.93rem; }}
.side-foot {{ color: {FAINT}; font-size: 0.78rem; line-height: 1.5; margin-top: 2.2rem;
             border-top: 1px solid {LINE}; padding-top: 0.9rem; }}

/* ---------- page heading ---------- */
.page-title {{ font-size: clamp(1.35rem, 2.5vw, 1.7rem); font-weight: 400; color: {TEXT}; margin: 0 0 0.35rem 0; }}
.page-desc {{ color: {MUTED}; font-size: clamp(0.9rem, 1.3vw, 0.98rem); margin-bottom: 1.6rem; max-width: 820px; line-height: 1.5; }}

/* ---------- KPI tiles ---------- */
.kpi {{ background: {PANEL}; padding: 1rem 1.1rem 1.05rem 1.1rem; height: 100%; }}
.kpi .lbl {{ display: flex; align-items: center; gap: 0.5rem; color: {MUTED}; font-size: 0.86rem; }}
.kpi .lbl span {{ border-bottom: 1px dotted {FAINT}; }}
.kpi .val {{ color: {TEXT}; font-size: clamp(1.45rem, 2.3vw, 2.05rem); font-weight: 400; margin-top: 0.35rem; line-height: 1.15; }}
.kpi .sub {{ color: {MUTED}; font-size: 0.8rem; margin-top: 0.3rem; }}

/* ---------- cards (keyed Streamlit containers) ---------- */
[class*="st-key-card"] {{ background: {PANEL}; padding: 1.1rem 1.15rem 0.6rem 1.15rem; gap: 0.4rem; }}
.card-title {{ color: {TEXT}; font-size: 1.05rem; font-weight: 500; }}
.card-desc {{ color: {MUTED}; font-size: 0.88rem; line-height: 1.55; margin-top: 0.2rem; }}

/* ---------- tables ---------- */
.table-wrap {{ width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table.grid {{ width: 100%; min-width: 480px; border-collapse: collapse; font-size: 0.9rem; margin-top: 0.4rem; }}
table.grid th {{ background: {PANEL_2}; color: {TEXT}; font-weight: 400; text-align: left;
                padding: 0.6rem 0.8rem; border: 1px solid {LINE}; white-space: nowrap; }}
table.grid td {{ padding: 0.6rem 0.8rem; border: 1px solid {LINE}; color: {TEXT}; white-space: nowrap; }}
table.grid .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.grid .muted {{ color: {MUTED}; }}
.sq {{ display: inline-block; width: 9px; height: 9px; margin-right: 0.55rem; }}

/* ---------- result list (recommendations) ---------- */
.panel {{ border: 1px solid {LINE}; background: {BG}; }}
.panel-head {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem 1rem;
              padding: 1rem 1.1rem; font-size: clamp(1rem, 1.5vw, 1.2rem); color: {TEXT}; }}
.panel-head .q {{ display: flex; align-items: center; gap: 0.8rem; min-width: 0; overflow-wrap: anywhere; }}
.panel-head .tools {{ color: {MUTED}; font-size: 0.88rem; display: flex; gap: 1.2rem; flex-wrap: wrap; }}
.row {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
       margin: 0 0.5rem; padding: 0.85rem 0.6rem; border-top: 1px solid {LINE}; font-size: 0.95rem; }}
.row .f {{ color: {FAINT}; margin-right: 0.55rem; }}
.row .v {{ color: {TEXT}; margin-right: 1.3rem; overflow-wrap: anywhere; }}
.row .score {{ color: {MUTED}; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.bar {{ display: inline-block; height: 3px; background: {MINT}; vertical-align: middle; margin-left: 0.7rem; }}
.panel-foot {{ border-top: 1px solid {LINE}; margin: 0 0.5rem; padding: 0.9rem 0.6rem; color: {MUTED}; font-size: 0.88rem; }}

/* ---------- chips ---------- */
.chips {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.5rem 0 1rem 0; }}
.chip {{ background: {PANEL_2}; color: {TEXT}; padding: 0.3rem 0.65rem; font-size: 0.86rem; border-radius: 999px; }}
.chip b {{ color: {MUTED}; font-weight: 400; margin-left: 0.4rem; }}
.chip.on {{ outline: 1px solid {FAINT}; }}
.sec {{ display: flex; align-items: center; gap: 0.6rem; color: {TEXT}; font-size: 1.15rem; margin: 0.4rem 0 0.6rem 0; }}
.sublbl {{ color: {MUTED}; font-size: 0.86rem; margin-top: 0.3rem; }}

/* ---------- segment result ---------- */
.verdict {{ border: 1px solid {LINE}; background: {PANEL}; padding: 1.3rem 1.4rem; margin: 1.2rem 0 0.8rem 0; }}
.verdict .k {{ color: {MUTED}; font-size: 0.86rem; display: flex; align-items: center; gap: 0.5rem; }}
.verdict .t {{ color: {TEXT}; font-size: clamp(1.4rem, 2.8vw, 1.9rem); font-weight: 400; margin: 0.35rem 0 0.4rem 0; }}
.verdict .d {{ color: {MUTED}; font-size: 0.95rem; line-height: 1.55; max-width: 780px; }}

/* ---------- main-area widgets ---------- */
[data-testid="stMain"] .stButton button[kind="primary"] {{
    background: {TEXT}; color: #0a0a0b; border: 1px solid {TEXT}; font-weight: 500; padding: 0.5rem 1.3rem;
}}
[data-testid="stMain"] .stButton button[kind="primary"]:hover {{ background: #ffffff; border-color: #ffffff; }}
[data-testid="stWidgetLabel"] p {{ color: {MUTED}; font-size: 0.86rem; }}
.mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 0.88em; }}

/* ---------- tablet & mobile responsiveness ---------- */
@media (max-width: 900px) {{
    .stMainBlockContainer {{ padding-left: 1.25rem; padding-right: 1.25rem; padding-top: 0.9rem; }}
    .topbar {{ margin-bottom: 1.1rem; }}
    .page-desc {{ margin-bottom: 1.2rem; }}
}}
@media (max-width: 640px) {{
    .stMainBlockContainer {{ padding-left: 0.85rem; padding-right: 0.85rem; padding-top: 0.7rem; }}
    [class*="st-key-card"] {{ padding: 0.9rem 0.85rem 0.5rem 0.85rem; }}
    .row {{ flex-direction: column; align-items: flex-start; gap: 0.35rem; margin: 0 0.35rem; padding: 0.75rem 0.45rem; }}
    .row .v {{ margin-right: 0; }}
    .verdict {{ padding: 1rem 1rem; }}
    [data-testid="stIFrame"] iframe {{ max-height: 62vh; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- small helpers ----------
def pixel_icon(seed: str, size: int = 14, color: str = "currentColor") -> str:
    """A tiny symmetric 5x5 pixel glyph derived from a string, used as an icon."""
    h = hashlib.md5(seed.encode()).digest()
    cell = size / 5
    rects = []
    for y in range(5):
        for x in range(3):
            if h[y * 3 + x] % 2:
                for xx in {x, 4 - x}:
                    rects.append(
                        f'<rect x="{xx * cell:.1f}" y="{y * cell:.1f}" width="{cell:.1f}" height="{cell:.1f}"/>'
                    )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" fill="{color}" '
        f'style="flex:none">{"".join(rects)}</svg>'
    )


def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi"><div class="lbl">{pixel_icon(label, 13, MUTED)}<span>{label}</span></div>'
        f'<div class="val">{value}</div>{sub_html}</div>'
    )


def card_header(title: str, desc: str = "") -> None:
    desc_html = f'<div class="card-desc">{desc}</div>' if desc else ""
    st.markdown(f'<div class="card-title">{title}</div>{desc_html}', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=MUTED, size=12),
        margin=dict(l=4, r=4, t=10, b=4),
        height=height,
        showlegend=False,
        hoverlabel=dict(bgcolor=PANEL_2, bordercolor=LINE, font_color=TEXT),
    )
    fig.update_xaxes(gridcolor="#1f1f24", zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor="#1f1f24", zerolinecolor=LINE, linecolor=LINE)
    return fig


def topbar(page_name: str) -> None:
    st.markdown(
        f"""
        <div class="topbar">
            <div class="crumbs">
                <span class="item">{pixel_icon("retail", 14, TEXT)} online-retail</span>
                <span class="sep">›</span>
                <span class="item">{pixel_icon(page_name, 14, TEXT)} {page_name}</span>
            </div>
            <div class="meta"><span><span class="dot"></span>Models loaded</span><span>K-Means · K=4</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rfm_3d(rfm: pd.DataFrame, auto_rotate: bool, log_scale: bool, height: int = 640) -> None:
    """Interactive 3D RFM scatter, rendered with plotly.js so it can rotate on its own."""
    fig = go.Figure()
    # Big groups first so the small, important ones draw on top.
    draw_order = ["Occasional", "At-Risk", "Regular", "High-Value"]
    style = {
        "Occasional": dict(size=3.2, opacity=0.55),
        "At-Risk": dict(size=3.6, opacity=0.75),
        "Regular": dict(size=5, opacity=0.95),
        "High-Value": dict(size=8, opacity=1.0),
    }
    for s in draw_order:
        d = rfm[rfm["Segment"] == s]
        if d.empty:
            continue
        fig.add_trace(
            go.Scatter3d(
                x=d["Recency"], y=d["Frequency"], z=d["Monetary"],
                mode="markers", name=f"{s}  {len(d):,}", legendgroup=s,
                marker=dict(
                    size=style[s]["size"], color=SEGMENT_COLORS[s], opacity=style[s]["opacity"],
                    line=dict(width=0),
                ),
                projection=dict(z=dict(show=True, opacity=0.07, scale=0.7)),
                customdata=d["CustomerID"],
                hovertemplate=(
                    f"<b>{s}</b> · customer %{{customdata}}<br>"
                    "Recency %{x} days<br>Orders %{y}<br>Spend £%{z:,.0f}<extra></extra>"
                ),
            )
        )
    med = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].median().reindex(draw_order).dropna()
    fig.add_trace(
        go.Scatter3d(
            x=med["Recency"], y=med["Frequency"], z=med["Monetary"],
            mode="markers+text", name="Segment medians",
            text=[f"  {s}" for s in med.index], textposition="middle right",
            textfont=dict(color=TEXT, size=12, family="Inter, sans-serif"),
            marker=dict(
                symbol="diamond", size=9, color=[SEGMENT_COLORS[s] for s in med.index],
                line=dict(color=BG, width=2),
            ),
            hovertemplate="<b>%{text} median</b><br>Recency %{x:.0f} days<br>Orders %{y:.0f}<br>Spend £%{z:,.0f}<extra></extra>",
        )
    )

    def axis(title: str, log: bool) -> dict:
        return dict(
            title=dict(text=title, font=dict(color=TEXT, size=12)),
            type="log" if log else "linear",
            backgroundcolor="#101013", showbackground=True,
            gridcolor="#2a2a30", zerolinecolor=LINE, linecolor=LINE,
            tickfont=dict(color=MUTED, size=10),
            showspikes=True, spikecolor=FAINT, spikethickness=1,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        autosize=True,
        margin=dict(l=0, r=0, t=0, b=0),
        font=dict(family="Inter, sans-serif", color=MUTED),
        hoverlabel=dict(bgcolor=PANEL_2, bordercolor=LINE, font=dict(color=TEXT, family="Inter, sans-serif")),
        legend=dict(
            orientation="h", x=0, y=1.0, yanchor="top", bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT, size=12), itemsizing="constant",
        ),
        scene=dict(
            xaxis=axis("Recency, days", False),
            yaxis=axis("Orders", log_scale),
            zaxis=axis("Spend, £", log_scale),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.65, y=1.55, z=0.85), center=dict(x=0, y=0, z=-0.08)),
            bgcolor="rgba(0,0,0,0)",
        ),
    )

    chart = fig.to_html(
        full_html=False, include_plotlyjs="cdn", div_id="rfm3d",
        config={"displayModeBar": False, "responsive": True, "scrollZoom": True},
    )
    script = """
<script>
(function () {
  const AUTO = %s;
  function start() {
    const gd = document.getElementById('rfm3d');
    if (!gd || !window.Plotly || !gd._fullLayout || !gd._fullLayout.scene) { return setTimeout(start, 100); }
    let e = gd._fullLayout.scene.camera.eye;
    let r = Math.hypot(e.x, e.y), z = e.z, a = Math.atan2(e.y, e.x);
    let paused = !AUTO, idle = null, last = 0;
    // Stop spinning while the user handles the chart; carry on from their angle after 3.5 s idle.
    function hold() {
      paused = true;
      clearTimeout(idle);
      if (AUTO) {
        idle = setTimeout(function () {
          const c = gd._fullLayout.scene.camera.eye;
          r = Math.hypot(c.x, c.y); z = c.z; a = Math.atan2(c.y, c.x);
          paused = false;
        }, 3500);
      }
    }
    ['mousedown', 'wheel', 'touchstart'].forEach(function (ev) { gd.addEventListener(ev, hold, { passive: true }); });
    gd.addEventListener('mousemove', function (ev) { if (ev.buttons) hold(); });
    window.addEventListener('resize', function () { Plotly.Plots.resize(gd); });
    function tick(t) {
      if (!paused && t - last > 33) {
        last = t; a += 0.0045;
        Plotly.relayout(gd, { 'scene.camera.eye': { x: r * Math.cos(a), y: r * Math.sin(a), z: z } });
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }
  start();
})();
</script>
""" % ("true" if auto_rotate else "false")
    page_html = (
        "<link href='https://fonts.googleapis.com/css2?family=Inter:wght@400;500&display=swap' rel='stylesheet'>"
        "<style>html,body{margin:0;padding:0;width:100%;height:100%;background:transparent;overflow:hidden;font-family:Inter,sans-serif}#rfm3d{width:100%;height:100%;}</style>"
        + chart
        + script
    )
    st.iframe(page_html, height=height + 10)


# ---------- data ----------
def get_product_recommendations(item_recs: dict, product: str) -> tuple[pd.Series, int, int, int]:
    """Return top-20 neighbor similarity scores and bucket counts for a product."""
    products = item_recs["products"]
    idx = item_recs["prod_to_idx"][product]
    entry = item_recs["recs"][str(idx)]
    top20_items = entry["top20"]
    top20 = pd.Series(
        [score for _, score in top20_items],
        index=[products[neighbor_idx] for neighbor_idx, _ in top20_items],
    )
    strong, some, none_ = entry["counts"]
    return top20, strong, some, none_


@st.cache_resource
def load_artifacts():
    required_files = [
        "artifacts/rfm_kmeans_model.pkl",
        "artifacts/rfm_scaler.pkl",
        "artifacts/cluster_label_map.pkl",
        "artifacts/rfm_segmented.csv",
    ]
    has_recs = os.path.exists("artifacts/item_recommendations.json.gz") or os.path.exists(
        "artifacts/item_similarity_df.pkl"
    )
    if (not all(os.path.exists(p) for p in required_files) or not has_recs) and os.path.exists(
        "online_retail.csv"
    ):
        from train_pipeline import run_pipeline

        with st.spinner("Building model artifacts from online_retail.csv..."):
            run_pipeline("online_retail.csv")

    with open("artifacts/rfm_kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("artifacts/rfm_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("artifacts/cluster_label_map.pkl", "rb") as f:
        label_map = pickle.load(f)

    if os.path.exists("artifacts/item_recommendations.json.gz"):
        with gzip.open("artifacts/item_recommendations.json.gz", "rt", encoding="utf-8") as f:
            item_recs = json.load(f)
    else:
        from train_pipeline import build_compact_recommendations

        with open("artifacts/item_similarity_df.pkl", "rb") as f:
            sim_df = pickle.load(f)
        item_recs = build_compact_recommendations(sim_df)
    item_recs["prod_to_idx"] = {p: i for i, p in enumerate(item_recs["products"])}

    rfm_df = pd.read_csv("artifacts/rfm_segmented.csv")
    return kmeans, scaler, label_map, item_recs, rfm_df


@st.cache_data
def compute_silhouette(_scaler, rfm: pd.DataFrame) -> float:
    X = _scaler.transform(rfm[["Recency", "Frequency", "Monetary"]])
    return float(silhouette_score(X, rfm["Cluster"]))


try:
    kmeans, scaler, label_map, item_recs, rfm_df = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    st.error(f"Model artifacts not found. Please run `python train_pipeline.py` first. ({e})")


# ---------- sidebar navigation ----------
NAV = [
    ("Overview", ["Home & EDA Overview"]),
    ("Models", ["Product Recommendation", "Customer Segmentation"]),
]
SHORT = {
    "Home & EDA Overview": "Overview",
    "Product Recommendation": "Recommendations",
    "Customer Segmentation": "Segmentation",
}
if "page" not in st.session_state:
    st.session_state.page = "Home & EDA Overview"


def go_to(p: str) -> None:
    st.session_state.page = p


with st.sidebar:
    st.markdown(
        f'<div class="brand">{pixel_icon("Shopper Spectrum", 20, TEXT)} Shopper Spectrum</div>',
        unsafe_allow_html=True,
    )
    for section, pages in NAV:
        st.markdown(f'<div class="nav-label">{section}</div>', unsafe_allow_html=True)
        for p in pages:
            st.button(
                SHORT[p],
                key=f"nav_{p}",
                type="primary" if st.session_state.page == p else "secondary",
                on_click=go_to,
                args=(p,),
                width="stretch",
            )
    st.markdown(
        '<div class="side-foot">RFM K-Means clustering and item-based collaborative '
        "filtering (cosine similarity).</div>",
        unsafe_allow_html=True,
    )

page = st.session_state.page


# ---------- pages ----------
if page == "Home & EDA Overview" and artifacts_loaded:
    topbar("Overview")
    st.markdown('<div class="page-title">Customer overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Purchasing behaviour, RFM segments and co-purchase affinities '
        "across 397,884 cleaned retail transactions.</div>",
        unsafe_allow_html=True,
    )

    sil = compute_silhouette(scaler, rfm_df)
    with st.grid(4, min_column_width=170, gap="small"):
        st.markdown(kpi("Customers", f"{len(rfm_df):,}"), unsafe_allow_html=True)
        st.markdown(kpi("Catalog products", f"{len(item_recs['products']):,}"), unsafe_allow_html=True)
        st.markdown(kpi("Total revenue", f"£{rfm_df['Monetary'].sum():,.0f}"), unsafe_allow_html=True)
        st.markdown(kpi("Silhouette, K=4", f"{sil:.3f}", "cluster separation, -1 to 1"), unsafe_allow_html=True)
    st.write("")

    seg = (
        rfm_df.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Recency=("Recency", "mean"),
            Frequency=("Frequency", "mean"),
            Monetary=("Monetary", "mean"),
            Revenue=("Monetary", "sum"),
        )
        .reindex(SEGMENT_ORDER)
        .dropna(how="all")
        .reset_index()
    )
    seg["CustShare"] = seg["Customers"] / seg["Customers"].sum() * 100
    seg["RevShare"] = seg["Revenue"] / seg["Revenue"].sum() * 100
    colors = [SEGMENT_COLORS[s] for s in seg["Segment"]]

    largest = seg.loc[seg["Customers"].idxmax()]
    top_rev = seg.loc[seg["RevShare"].idxmax()]

    with st.grid(2, min_column_width=320, gap="small"):
        with st.container(key="card_sizes"):
            card_header(
                "How customers split",
                f"{largest['Segment']} is the largest group, {largest['CustShare']:.1f} % of "
                f"{len(rfm_df):,} customers.",
            )
            fig = go.Figure(
                go.Bar(
                    x=seg["CustShare"], y=seg["Segment"], orientation="h", marker_color=colors,
                    text=[f"{v:.1f} %" for v in seg["CustShare"]], textposition="outside",
                    hovertemplate="%{y}: %{customdata:,} customers<extra></extra>",
                    customdata=seg["Customers"],
                )
            )
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(showgrid=False, showticklabels=False)
            st.plotly_chart(style_fig(fig, 260), width="stretch", config={"displayModeBar": False})
        with st.container(key="card_revenue"):
            card_header(
                "Where the revenue comes from",
                f"{top_rev['Segment']} customers bring in {top_rev['RevShare']:.1f} % of all revenue.",
            )
            fig = go.Figure(
                go.Bar(
                    x=seg["RevShare"], y=seg["Segment"], orientation="h", marker_color=colors,
                    text=[f"{v:.1f} %" for v in seg["RevShare"]], textposition="outside",
                    hovertemplate="%{y}: £%{customdata:,.0f}<extra></extra>",
                    customdata=seg["Revenue"],
                )
            )
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(showgrid=False, showticklabels=False)
            st.plotly_chart(style_fig(fig, 260), width="stretch", config={"displayModeBar": False})

    st.write("")
    with st.container(key="card_3d"):
        head, controls = st.columns([2.6, 1], vertical_alignment="center")
        with head:
            card_header(
                "RFM clusters in 3D",
                f"All {len(rfm_df):,} customers by recency, orders and spend. Drag to rotate, scroll to zoom, "
                "click a segment in the legend to hide it. Diamonds mark each segment's median customer.",
            )
        with controls:
            with st.container(horizontal=True, horizontal_alignment="right"):
                auto_rotate = st.toggle("Auto-rotate", value=True)
                log_scale = st.toggle(
                    "Log scale",
                    value=True,
                    help="Orders and spend are very skewed; log scale spreads the clusters out.",
                )
        render_rfm_3d(rfm_df, auto_rotate, log_scale)

    st.write("")
    with st.container(key="card_table"):
        card_header("Segment profile", "Average recency, frequency and spend for each segment.")
        rows = "".join(
            f"<tr><td><span class='sq' style='background:{SEGMENT_COLORS[r.Segment]}'></span>{r.Segment}</td>"
            f"<td class='num'>{r.Customers:,.0f}</td>"
            f"<td class='num'>{r.Recency:,.0f} d</td>"
            f"<td class='num'>{r.Frequency:,.1f}</td>"
            f"<td class='num'>£{r.Monetary:,.0f}</td></tr>"
            for r in seg.itertuples()
        )
        st.markdown(
            "<div class='table-wrap'><table class='grid'><tr><th>Segment</th><th class='num'>Customers</th>"
            "<th class='num'>Recency</th><th class='num'>Orders</th><th class='num'>Avg spend</th></tr>"
            f"{rows}</table></div><div style='height:0.8rem'></div>",
            unsafe_allow_html=True,
        )

elif page == "Product Recommendation" and artifacts_loaded:
    topbar("Recommendations")
    st.markdown('<div class="page-title">Product recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Pick a product to see the five items most often bought by the same '
        "customers, ranked by item-based collaborative filtering.</div>",
        unsafe_allow_html=True,
    )

    product_list = item_recs["products"]
    default_idx = (
        product_list.index("GREEN VINTAGE SPOT BEAKER") if "GREEN VINTAGE SPOT BEAKER" in product_list else 0
    )
    selected_product = st.selectbox("Product", options=product_list, index=default_idx)

    top20, strong, some, none_ = get_product_recommendations(item_recs, selected_product)
    scores = top20.iloc[:5]

    main, side = st.columns([2.3, 1], gap="small")
    with main:
        rows = "".join(
            f"<div class='row'><div><span class='f'>#{rank}</span>"
            f"<span class='f'>product</span><span class='v'>{html.escape(name)}</span></div>"
            f"<div class='score'>{score:.4f}<span class='bar' style='width:{max(score, 0) * 60:.0f}px'></span></div></div>"
            for rank, (name, score) in enumerate(scores.items(), start=1)
        )
        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-head">
                    <div class="q">{pixel_icon("search", 16, TEXT)} {html.escape(selected_product)}</div>
                    <div class="tools"><span>Top 5</span><span>Cosine similarity</span></div>
                </div>
                {rows}
                <div class="panel-foot">Scores range from 0 (never bought together) to 1 (bought by the same customers in the same proportions).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with side:
        st.markdown(
            f"""
            <div class="panel" style="padding:1.05rem 1.1rem;">
                <div class="sec">{pixel_icon("neighbours", 15, TEXT)} Neighbours</div>
                <div class="sublbl">Other products, by similarity to this one</div>
                <div class="chips">
                    <span class="chip on">0.5 and above<b>{strong:,}</b></span>
                    <span class="chip">below 0.5<b>{some:,}</b></span>
                    <span class="chip">never together<b>{none_:,}</b></span>
                </div>
                <div class="sec">{pixel_icon("curve", 15, TEXT)} Score curve</div>
                <div class="sublbl">The 20 closest products, highest first</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig = go.Figure(
            go.Bar(
                x=list(range(1, len(top20) + 1)), y=top20.values,
                marker_color=[MINT if i < 5 else "#3a3a42" for i in range(len(top20))],
                hovertext=[html.escape(n) for n in top20.index],
                hovertemplate="%{hovertext}<br>%{y:.4f}<extra></extra>",
            )
        )
        fig.update_yaxes(range=[0, 1.02], showgrid=False, showticklabels=False)
        fig.update_xaxes(showgrid=False, showticklabels=False)
        st.plotly_chart(style_fig(fig, 150), width="stretch", config={"displayModeBar": False})

elif page == "Customer Segmentation" and artifacts_loaded:
    topbar("Segmentation")
    st.markdown('<div class="page-title">Customer segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='page-desc'>Enter a shopper's recency, frequency and monetary values to place "
        "them in a behavioural segment.</div>",
        unsafe_allow_html=True,
    )

    with st.grid(3, min_column_width=210, gap="small"):
        recency = st.number_input("Recency, days since last purchase", min_value=0, max_value=1000, value=325, step=1)
        frequency = st.number_input("Frequency, number of purchases", min_value=1, max_value=500, value=1, step=1)
        monetary = st.number_input("Monetary, total spend in £", min_value=0.0, max_value=500000.0, value=765.00, step=10.0)

    if st.button("Predict segment", type="primary"):
        input_scaled = scaler.transform(pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"]))
        cluster_id = int(kmeans.predict(input_scaled)[0])
        segment = label_map[cluster_id]

        desc = {
            "High-Value": "VIP loyalists: recent, frequent and top-spending buyers. Good candidates for early access and loyalty rewards.",
            "Regular": "Steady core shoppers: consistent repeat buyers with a strong basket value. Good candidates for cross-sell bundles.",
            "Occasional": "Occasional shoppers: infrequent buyers with moderate recency. Good candidates for personalised re-engagement.",
            "At-Risk": "Churn-risk shoppers: a long time since the last purchase and few orders. Target them with win-back offers.",
        }[segment]
        color = SEGMENT_COLORS[segment]

        st.markdown(
            f"""
            <div class="verdict">
                <div class="k"><span class="sq" style="background:{color};margin:0"></span>Predicted segment · cluster {cluster_id}</div>
                <div class="t">{segment}</div>
                <div class="d">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        avg = rfm_df[rfm_df["Segment"] == segment][["Recency", "Frequency", "Monetary"]].mean()
        with st.grid(3, min_column_width=170, gap="small"):
            st.markdown(kpi("Recency", f"{recency:,} d", f"segment average {avg['Recency']:,.0f} d"), unsafe_allow_html=True)
            st.markdown(kpi("Frequency", f"{frequency:,}", f"segment average {avg['Frequency']:,.1f}"), unsafe_allow_html=True)
            st.markdown(kpi("Monetary", f"£{monetary:,.0f}", f"segment average £{avg['Monetary']:,.0f}"), unsafe_allow_html=True)
