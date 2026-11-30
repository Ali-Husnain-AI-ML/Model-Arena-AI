from __future__ import annotations

import html
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.agent import run_agent
from app.evaluation import get_evaluation_summary, get_recent_events
from app.memory import get_recent_experiments


# -----------------------------------------------------------------------------
# PATHS & PAGE CONFIG
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Model Arena AI",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# DESIGN SYSTEM
# -----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #14243A;
        --navy-2: #1B3552;
        --teal: #147D78;
        --teal-dark: #106A66;
        --ink: #18283D;
        --muted: #718096;
        --line: #E7ECF2;
        --canvas: #F4F7FA;
        --white: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(244,247,250,0.94); }
    [data-testid="stToolbar"] { right: 1rem; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { max-width: 1500px; padding: 1.35rem 2.2rem 3rem; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #14243A 0%, #102033 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.35rem 1rem 1rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span { color: #DCE6F0; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }
    [data-testid="stSidebar"] label { color: #9FB1C5 !important; font-size: 0.72rem !important; font-weight: 700 !important; letter-spacing: .11em; }
    [data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.28rem; }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 9px;
        padding: .58rem .68rem;
        margin: 0;
        transition: all .15s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255,255,255,.07);
        border-color: rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {
        background: rgba(38, 166, 154, .18);
        border-color: rgba(72, 201, 190, .25);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label p { color: #EAF2F8 !important; font-weight: 600; }

    /* Typography */
    h1, h2, h3 { color: var(--ink) !important; font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; }
    h1 { font-size: 2rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.35rem !important; font-weight: 750 !important; }
    h3 { font-size: 1.03rem !important; font-weight: 750 !important; }
    p, li { color: #526276; }
    [data-testid="stCaptionContainer"] p { color: #8390A1; }

    /* Inputs and buttons */
    .stTextInput input, .stSelectbox [data-baseweb="select"],
    .stMultiSelect [data-baseweb="select"], .stNumberInput input {
        border-radius: 9px !important;
    }
    [data-testid="stFileUploader"] section {
        background: #FFFFFF;
        border: 1.5px dashed #B9C9D5;
        border-radius: 13px;
        padding: 1.2rem;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        min-height: 2.65rem;
        font-weight: 700;
        border: 1px solid #DCE4EB;
        transition: all .15s ease;
    }
    .stButton > button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
        color: white;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
        color: white;
    }
    .stDownloadButton > button { background: #FFFFFF; color: var(--navy); }
    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 11px; overflow: hidden; }
    div[data-testid="stAlert"] { border-radius: 10px; }

    /* Custom components */
    .brand-wrap { display:flex; align-items:center; gap: .72rem; padding:.25rem .2rem 1rem; }
    .brand-mark {
        width: 42px; height: 42px; border-radius: 12px;
        display:flex; align-items:center; justify-content:center;
        background: linear-gradient(145deg, #25A69A, #116D75);
        color:white; font-family:'Manrope',sans-serif; font-weight:800; font-size:1rem;
        box-shadow: 0 7px 20px rgba(10, 160, 148, .2);
    }
    .brand-name { color:#FFFFFF; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.02rem; line-height:1.2; }
    .brand-sub { color:#92A7BB; font-size:.68rem; margin-top:.18rem; letter-spacing:.04em; }
    .side-status { border:1px solid rgba(255,255,255,.1); background:rgba(255,255,255,.045); border-radius:11px; padding:.75rem .8rem; margin-top:.3rem; }
    .side-status-title { color:#9FB1C5; font-size:.66rem; font-weight:800; letter-spacing:.12em; margin-bottom:.55rem; }
    .side-status-row { display:flex; align-items:center; justify-content:space-between; color:#E3ECF4; font-size:.76rem; padding:.22rem 0; }
    .status-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#45C69A; margin-right:.42rem; }
    .side-foot { color:#8296AA; font-size:.68rem; line-height:1.5; padding:.8rem .2rem 0; }

    .page-head { display:flex; align-items:flex-start; justify-content:space-between; gap:1rem; margin:.15rem 0 1.25rem; }
    .page-eyebrow { color:var(--teal); font-size:.68rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.35rem; }
    .page-title { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:800; font-size:1.85rem; line-height:1.18; letter-spacing:-.045em; }
    .page-description { color:#738195; font-size:.9rem; margin-top:.38rem; }
    .local-pill { white-space:nowrap; border:1px solid #D9E8E5; background:#F0F8F6; color:#16766E; font-size:.72rem; font-weight:750; border-radius:999px; padding:.48rem .72rem; margin-top:.25rem; }

    .hero {
        background:linear-gradient(112deg, #172A43 0%, #1A3B55 58%, #176B70 100%);
        border-radius:17px; padding:1.5rem 1.65rem; color:white;
        box-shadow:0 12px 28px rgba(20,36,58,.11); margin-bottom:1.2rem;
    }
    .hero-kicker { color:#8ED5CD; font-size:.68rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
    .hero-title { color:white; font-family:'Manrope',sans-serif; font-size:1.65rem; font-weight:800; letter-spacing:-.04em; margin:.48rem 0 .35rem; }
    .hero-copy { color:#D3E0E8; font-size:.88rem; max-width:720px; line-height:1.6; }
    .hero-tag { display:inline-block; margin-top:.9rem; padding:.38rem .65rem; border:1px solid rgba(255,255,255,.2); border-radius:7px; color:#E7F7F3; font-size:.7rem; font-weight:700; }

    .metric-card { background:white; border:1px solid #E6ECF2; border-radius:13px; padding:1rem 1.05rem .95rem; min-height:118px; box-shadow:0 3px 12px rgba(19,42,66,.035); }
    .metric-label { color:#718096; font-size:.72rem; font-weight:700; letter-spacing:.025em; }
    .metric-value { color:#172B45; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.62rem; line-height:1.3; margin:.32rem 0 .12rem; letter-spacing:-.04em; }
    .metric-note { color:#94A0AE; font-size:.69rem; }
    .section-card { background:white; border:1px solid #E6ECF2; border-radius:13px; padding:1rem 1.1rem; box-shadow:0 3px 12px rgba(19,42,66,.025); }
    .section-kicker { color:#8492A3; font-size:.66rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.5rem; }
    .winner-card { background:#F0F8F6; border:1px solid #D8EBE6; border-radius:12px; padding:1rem 1.05rem; }
    .winner-label { color:#43847D; font-size:.68rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; }
    .winner-name { color:#145B57; font-family:'Manrope',sans-serif; font-size:1.2rem; font-weight:800; margin-top:.25rem; }
    .empty-state { background:white; border:1px dashed #CBD6E1; border-radius:14px; padding:2rem 1.4rem; text-align:center; }
    .empty-icon { font-size:1.8rem; margin-bottom:.55rem; }
    .empty-title { color:#24374D; font-family:'Manrope',sans-serif; font-weight:800; font-size:1rem; }
    .empty-copy { color:#8290A1; font-size:.8rem; margin-top:.3rem; }
    .step-chip { display:inline-block; color:#52677D; background:#F0F4F7; border:1px solid #E3EAF0; border-radius:7px; padding:.38rem .55rem; font-size:.72rem; font-weight:700; margin:.15rem .22rem .15rem 0; }
    .footer-line { border-top:1px solid #E4EAF0; margin-top:2rem; padding-top:.85rem; color:#9AA6B3; font-size:.69rem; }

    @media (max-width: 900px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .page-head { flex-direction:column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# DATA HELPERS
# -----------------------------------------------------------------------------


def safe_experiments(limit: int = 500) -> list[dict[str, Any]]:
    try:
        return get_recent_experiments(limit=limit)
    except Exception as exc:
        st.error(f"Could not load experiment history: {exc}")
        return []


def safe_evaluation_summary() -> dict[str, Any]:
    try:
        return get_evaluation_summary()
    except Exception:
        return {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "success_rate": 0.0,
        }


def safe_recent_events(limit: int = 50) -> list[dict[str, Any]]:
    try:
        return get_recent_events(limit=limit)
    except Exception:
        return []


def save_uploaded_dataset(uploaded_file) -> tuple[Path, str]:
    """Save the uploaded CSV safely and return absolute/relative paths."""
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(uploaded_file.name).stem).strip("_")
    safe_stem = safe_stem or "uploaded_dataset"
    destination = UPLOAD_DIR / f"{safe_stem}.csv"
    destination.write_bytes(uploaded_file.getvalue())
    relative = destination.relative_to(PROJECT_ROOT).as_posix()
    return destination, relative


def metric_card(label: str, value: str, note: str = "") -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{html.escape(label)}</div>
      <div class="metric-value">{html.escape(value)}</div>
      <div class="metric-note">{html.escape(note)}</div>
    </div>
    """


def page_header(title: str, description: str, eyebrow: str = "WORKSPACE") -> None:
    st.markdown(
        f"""
        <div class="page-head">
          <div>
            <div class="page-eyebrow">{html.escape(eyebrow)}</div>
            <div class="page-title">{html.escape(title)}</div>
            <div class="page-description">{html.escape(description)}</div>
          </div>
          <div class="local-pill">● &nbsp; LOCAL AI WORKSPACE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_leaderboard(leaderboard: list[dict[str, Any]], key_prefix: str = "board") -> None:
    if not leaderboard:
        st.info("No successful model results are available for this experiment.")
        return

    rows = [row for row in leaderboard if row.get("status", "success") == "success"]
    if not rows:
        st.warning("All model runs failed. Check the experiment logs.")
        return

    frame = pd.DataFrame(rows).copy()
    frame.insert(0, "Rank", range(1, len(frame) + 1))
    frame = frame.rename(
        columns={
            "model_name": "Model",
            "accuracy": "Accuracy (%)",
            "precision": "Precision (%)",
            "recall": "Recall (%)",
            "f1_score": "F1-score (%)",
            "training_time": "Training time (s)",
        }
    )

    for column in ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)"]:
        if column in frame.columns:
            frame[column] = (frame[column] * 100).round(2)
    if "Training time (s)" in frame.columns:
        frame["Training time (s)"] = frame["Training time (s)"].round(4)

    visible = [
        col for col in ["Rank", "Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)", "Training time (s)"]
        if col in frame.columns
    ]
    st.dataframe(frame[visible], use_container_width=True, hide_index=True, key=f"{key_prefix}_table")

    chart_frame = pd.DataFrame(rows).sort_values("f1_score", ascending=True)
    fig = px.bar(
        chart_frame,
        x="f1_score",
        y="model_name",
        orientation="h",
        text=chart_frame["f1_score"].map(lambda value: f"{value:.1%}"),
        labels={"f1_score": "Weighted F1-score", "model_name": "Model"},
        color_discrete_sequence=["#147D78"],
    )
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(
        height=max(250, 76 * len(chart_frame)),
        margin=dict(l=8, r=55, t=18, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#526276", size=12),
        xaxis=dict(range=[0, 1.12], tickformat=".0%", gridcolor="#E9EEF3", zeroline=False),
        yaxis=dict(title=None, gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_chart", config={"displayModeBar": False})


def render_experiment_detail(experiment: dict[str, Any], key_prefix: str = "detail") -> None:
    st.markdown(
        f"""
        <div class="winner-card">
          <div class="winner-label">Top-ranked model · Experiment #{experiment['id']}</div>
          <div class="winner-name">{html.escape(str(experiment['best_model']))}</div>
          <div style="color:#64857F;font-size:.75rem;margin-top:.25rem">
            {html.escape(str(experiment['dataset_name']))} &nbsp;·&nbsp; Target: {html.escape(str(experiment['target_column']))}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.caption(
        f"Training records: {experiment.get('train_size', '—')}  ·  "
        f"Testing records: {experiment.get('test_size', '—')}  ·  "
        f"Created: {experiment.get('created_at', '—')}"
    )
    render_leaderboard(experiment.get("leaderboard", []), key_prefix=key_prefix)


# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------

NAV_ITEMS = [
    "Overview",
    "New Experiment",
    "Model Leaderboard",
    "Experiment History",
    "Agent Monitoring",
    "Reports",
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
          <div class="brand-mark">MA</div>
          <div>
            <div class="brand-name">Model Arena AI</div>
            <div class="brand-sub">ML EXPERIMENTATION STUDIO</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.3rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-kicker' style='color:#92A7BB'>NAVIGATION</div>", unsafe_allow_html=True)

    if "navigation" not in st.session_state:
        st.session_state.navigation = "Overview"

    page = st.radio(
        "Navigation",
        NAV_ITEMS,
        key="navigation",
        label_visibility="collapsed",
    )

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="side-status">
          <div class="side-status-title">WORKSPACE STATUS</div>
          <div class="side-status-row"><span><i class="status-dot"></i>Python environment</span><b>Ready</b></div>
          <div class="side-status-row"><span><i class="status-dot"></i>Gemma 3:4B</span><b>Configured</b></div>
          <div class="side-status-row"><span><i class="status-dot"></i>SQLite memory</span><b>Enabled</b></div>
        </div>
        <div class="side-foot">Local-first machine learning workspace.<br/>Your uploaded datasets stay in this project folder.</div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# OVERVIEW
# -----------------------------------------------------------------------------

if page == "Overview":
    page_header(
        "Your ML workspace",
        "Run experiments, compare models and understand their performance.",
        "OVERVIEW",
    )

    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">AUTONOMOUS ML EXPERIMENTATION</div>
          <div class="hero-title">Turn datasets into decisions.</div>
          <div class="hero-copy">Upload a tabular dataset, run a model tournament and let your local AI agent explain the results. Every experiment is recorded for review.</div>
          <div class="hero-tag">PYTHON &nbsp;·&nbsp; LANGGRAPH &nbsp;·&nbsp; OLLAMA</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    experiments = safe_experiments()
    evaluation = safe_evaluation_summary()
    latest = experiments[0] if experiments else None
    total_models = sum(len(item.get("leaderboard", [])) for item in experiments)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(metric_card("SAVED EXPERIMENTS", str(len(experiments)), "Stored in your local SQLite database"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("MODEL RUNS", str(total_models), "Successful and recorded model results"), unsafe_allow_html=True)
    with m3:
        st.markdown(metric_card("AGENT SUCCESS RATE", f"{evaluation['success_rate']:.1f}%", f"{evaluation['successful_executions']} successful tool executions"), unsafe_allow_html=True)
    with m4:
        st.markdown(metric_card("LATEST TOP MODEL", latest["best_model"] if latest else "—", f"Experiment #{latest['id']}" if latest else "Run your first experiment"), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.45, 1], gap="large")

    with left:
        st.markdown("### Recent experiments")
        if experiments:
            recent = pd.DataFrame(
                [
                    {
                        "Experiment": f"#{item['id']}",
                        "Dataset": item["dataset_name"],
                        "Target": item["target_column"],
                        "Top model": item["best_model"],
                        "Date": str(item["created_at"])[:16].replace("T", " "),
                    }
                    for item in experiments[:6]
                ]
            )
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                "<div class='empty-state'><div class='empty-icon'>▤</div><div class='empty-title'>Your experiment history starts here</div><div class='empty-copy'>Run your first model tournament to see datasets, rankings and results in this space.</div></div>",
                unsafe_allow_html=True,
            )

    with right:
        st.markdown("### Get started")
        st.markdown(
            """
            <div class="section-card">
              <div class="section-kicker">THREE SIMPLE STEPS</div>
              <div style="color:#20364D;font-weight:750;margin:.45rem 0">01 &nbsp; Upload a CSV</div>
              <div style="color:#8290A1;font-size:.78rem">Choose a tabular dataset from your computer.</div>
              <hr style="border:0;border-top:1px solid #EAF0F4;margin:.8rem 0"/>
              <div style="color:#20364D;font-weight:750;margin:.45rem 0">02 &nbsp; Configure the target</div>
              <div style="color:#8290A1;font-size:.78rem">Select what you want the models to predict.</div>
              <hr style="border:0;border-top:1px solid #EAF0F4;margin:.8rem 0"/>
              <div style="color:#20364D;font-weight:750;margin:.45rem 0">03 &nbsp; Run the tournament</div>
              <div style="color:#8290A1;font-size:.78rem">Compare metrics and save your experiment.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("＋  Create new experiment", type="primary", use_container_width=True):
            st.session_state.navigation = "New Experiment"
            st.rerun()

    if latest:
        st.write("")
        st.markdown("### Latest model comparison")
        render_leaderboard(latest.get("leaderboard", []), key_prefix="overview_latest")


# -----------------------------------------------------------------------------
# NEW EXPERIMENT
# -----------------------------------------------------------------------------

elif page == "New Experiment":
    page_header(
        "Create an experiment",
        "Upload your dataset, configure the prediction target and launch an ML tournament.",
        "NEW EXPERIMENT",
    )

    st.markdown(
        "<div class='section-card'><span class='step-chip'>1 &nbsp; Upload</span><span class='step-chip'>2 &nbsp; Configure</span><span class='step-chip'>3 &nbsp; Run & review</span></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    uploaded_file = st.file_uploader(
        "Choose a CSV dataset",
        type=["csv"],
        help="For this first version, Model Arena supports tabular CSV classification datasets.",
    )

    if uploaded_file is None:
        st.markdown(
            "<div class='empty-state'><div class='empty-icon'>⇧</div><div class='empty-title'>Drop your dataset here</div><div class='empty-copy'>CSV format · The file will be saved locally inside data/uploads.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        try:
            raw_bytes = uploaded_file.getvalue()
            preview_df = pd.read_csv(io.BytesIO(raw_bytes))
            if preview_df.empty:
                st.error("The uploaded CSV has no data rows.")
                st.stop()
            if len(preview_df.columns) < 2:
                st.error("Please upload a dataset with at least one feature and one target column.")
                st.stop()

            st.success(f"Dataset loaded: {uploaded_file.name}")
            p1, p2, p3 = st.columns(3)
            p1.metric("Rows", f"{len(preview_df):,}")
            p2.metric("Columns", f"{len(preview_df.columns):,}")
            p3.metric("Missing cells", f"{int(preview_df.isna().sum().sum()):,}")

            with st.expander("Preview dataset", expanded=True):
                st.dataframe(preview_df.head(10), use_container_width=True, hide_index=True)

            st.markdown("### Experiment configuration")
            config_col, info_col = st.columns([1.15, 1], gap="large")
            with config_col:
                target_column = st.selectbox(
                    "Prediction target",
                    options=list(preview_df.columns),
                    help="Select the column the models should learn to predict.",
                )
                candidate_ids = [
                    col for col in preview_df.columns
                    if col != target_column and (col.lower() in {"id", "customer_id", "row_id"} or col.lower().endswith("_id"))
                ]
                possible_features = [col for col in preview_df.columns if col != target_column]
                drop_columns = st.multiselect(
                    "Exclude columns (optional)",
                    options=possible_features,
                    default=candidate_ids,
                    help="Exclude identifiers or columns that should not be used as prediction features.",
                )
            with info_col:
                unique_target_values = preview_df[target_column].nunique(dropna=True)
                st.markdown(
                    f"""
                    <div class="section-card">
                      <div class="section-kicker">TARGET SUMMARY</div>
                      <div style="font-size:1.15rem;color:#20364D;font-weight:800">{html.escape(str(target_column))}</div>
                      <div style="color:#8290A1;font-size:.78rem;margin-top:.3rem">{unique_target_values:,} unique non-empty value(s)</div>
                      <hr style="border:0;border-top:1px solid #EAF0F4;margin:.8rem 0"/>
                      <div style="color:#526276;font-size:.78rem">Problem type: <b>Classification</b></div>
                      <div style="color:#8290A1;font-size:.73rem;margin-top:.3rem">This MVP is designed for categorical prediction targets.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if unique_target_values > 30:
                st.warning("The selected target has more than 30 unique values. Confirm that this is a classification problem before running the tournament.")
            if len(preview_df) < 100:
                st.warning("This dataset is small. The test split may contain too few records for a meaningful model comparison. Use a larger dataset for reliable conclusions.")

            action_a, action_b = st.columns(2, gap="medium")
            with action_a:
                inspect_clicked = st.button("Inspect dataset", use_container_width=True)
            with action_b:
                run_clicked = st.button("Run model tournament", type="primary", use_container_width=True)

            if inspect_clicked or run_clicked:
                dataset_path, relative_path = save_uploaded_dataset(uploaded_file)
                st.session_state.last_uploaded_path = relative_path
                st.session_state.last_uploaded_name = dataset_path.name

            if inspect_clicked:
                with st.spinner("Inspecting dataset quality..."):
                    result = run_agent(
                        user_request="Inspect this dataset and report its structure, missing values, duplicates and target distribution.",
                        dataset_path=relative_path,
                        target_column=target_column,
                    )
                if result.get("error"):
                    st.error(result["error"])
                elif isinstance(result.get("result"), dict):
                    inspection = result["result"].get("report", {})
                    st.success("Dataset inspection completed.")
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Rows", inspection.get("rows", "—"))
                    q2.metric("Columns", inspection.get("columns", "—"))
                    q3.metric("Duplicate rows", inspection.get("duplicate_rows", "—"))
                    q4.metric("Columns with missing values", len(inspection.get("missing_values", {})))
                    if inspection.get("missing_values"):
                        st.markdown("**Missing-value detail**")
                        st.json(inspection["missing_values"])
                    if inspection.get("warnings"):
                        for warning in inspection["warnings"]:
                            st.warning(warning)
                    else:
                        st.success("No dataset quality warnings were detected by the basic inspector.")
                else:
                    st.error("The agent did not return an inspection result.")

            if run_clicked:
                if preview_df[target_column].dropna().nunique() < 2:
                    st.error("The target column must contain at least two classes.")
                elif target_column in drop_columns:
                    st.error("The target column cannot be excluded.")
                else:
                    with st.spinner("Gemma is routing the request and the ML tournament is running. This can take a little while..."):
                        result = run_agent(
                            user_request="Train suitable classification models on this dataset, evaluate them and compare their performance in a model tournament.",
                            dataset_path=relative_path,
                            target_column=target_column,
                            drop_columns=drop_columns,
                        )
                    if result.get("error"):
                        st.error(result["error"])
                    elif isinstance(result.get("result"), dict) and result["result"].get("leaderboard"):
                        tournament = result["result"]
                        st.session_state.latest_tournament = tournament
                        st.session_state.latest_route = result.get("route", "run_tournament")
                        st.success(f"Tournament completed · Experiment #{tournament['experiment_id']}")
                        st.markdown("### Tournament results")
                        render_experiment_detail(
                            {
                                "id": tournament["experiment_id"],
                                "dataset_name": tournament["dataset_name"],
                                "target_column": target_column,
                                "best_model": tournament["winner"],
                                "train_size": tournament["train_size"],
                                "test_size": tournament["test_size"],
                                "leaderboard": tournament["leaderboard"],
                            },
                            key_prefix=f"new_{tournament['experiment_id']}",
                        )
                        if tournament["test_size"] < 30:
                            st.warning("Only a small number of test records were used. Treat these metrics as a pipeline check, not as a reliable estimate of real-world performance.")
                        st.info("Model rankings are based on weighted F1-score. Check the class distribution and problem objective before selecting a model for real use.")
                    else:
                        st.error("The agent did not return a valid tournament result. Check Agent Monitoring for details.")

        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")


# -----------------------------------------------------------------------------
# MODEL LEADERBOARD
# -----------------------------------------------------------------------------

elif page == "Model Leaderboard":
    page_header(
        "Model leaderboard",
        "Compare the models from any saved tournament using consistent evaluation metrics.",
        "MODEL COMPARISON",
    )
    experiments = safe_experiments()
    if not experiments:
        st.markdown("<div class='empty-state'><div class='empty-icon'>🏆</div><div class='empty-title'>No tournament results yet</div><div class='empty-copy'>Run a new experiment to populate the leaderboard.</div></div>", unsafe_allow_html=True)
    else:
        selected = st.selectbox(
            "Choose an experiment",
            experiments,
            format_func=lambda item: f"Experiment #{item['id']} · {item['dataset_name']} · {item['best_model']}",
            key="leaderboard_experiment",
        )
        render_experiment_detail(selected, key_prefix=f"leaderboard_{selected['id']}")
        best_rows = [row for row in selected.get("leaderboard", []) if row.get("model_name") == selected.get("best_model")]
        if best_rows and best_rows[0].get("confusion_matrix"):
            st.markdown("### Top model · Confusion matrix")
            matrix = best_rows[0]["confusion_matrix"]
            labels = best_rows[0].get("class_labels", [str(i) for i in range(len(matrix))])
            if len(matrix) and all(isinstance(row, list) for row in matrix):
                fig = go.Figure(data=go.Heatmap(
                    z=matrix,
                    x=[f"Predicted {label}" for label in labels],
                    y=[f"Actual {label}" for label in labels],
                    colorscale=[[0, "#E8F3F1"], [1, "#147D78"]],
                    text=matrix,
                    texttemplate="%{text}",
                    showscale=False,
                ))
                fig.update_layout(height=330, margin=dict(l=10, r=10, t=15, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#526276"))
                st.plotly_chart(fig, use_container_width=True, key=f"confusion_{selected['id']}", config={"displayModeBar": False})


# -----------------------------------------------------------------------------
# EXPERIMENT HISTORY
# -----------------------------------------------------------------------------

elif page == "Experiment History":
    page_header(
        "Experiment history",
        "Review previous runs saved in your local experiment database.",
        "HISTORY",
    )
    experiments = safe_experiments(limit=1000)
    if not experiments:
        st.markdown("<div class='empty-state'><div class='empty-icon'>◷</div><div class='empty-title'>No saved experiments</div><div class='empty-copy'>Completed tournaments will appear here automatically.</div></div>", unsafe_allow_html=True)
    else:
        history = pd.DataFrame([
            {
                "Experiment": f"#{item['id']}",
                "Dataset": item["dataset_name"],
                "Target": item["target_column"],
                "Recommended model": item["best_model"],
                "Train rows": item.get("train_size"),
                "Test rows": item.get("test_size"),
                "Created": str(item["created_at"]).replace("T", " "),
            }
            for item in experiments
        ])
        search = st.text_input("Search history", placeholder="Search by dataset, model or experiment ID...")
        if search:
            history = history[history.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)]
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(history)} matching experiment(s).")


# -----------------------------------------------------------------------------
# AGENT MONITORING
# -----------------------------------------------------------------------------

elif page == "Agent Monitoring":
    page_header(
        "Agent monitoring",
        "Inspect tool execution outcomes, failures and response times recorded by the agent.",
        "OBSERVABILITY",
    )
    summary = safe_evaluation_summary()
    events = safe_recent_events(100)

    a, b, c, d = st.columns(4)
    with a:
        st.markdown(metric_card("TOTAL EXECUTIONS", str(summary["total_executions"]), "Recorded tool calls"), unsafe_allow_html=True)
    with b:
        st.markdown(metric_card("SUCCESSFUL", str(summary["successful_executions"]), "Completed without errors"), unsafe_allow_html=True)
    with c:
        st.markdown(metric_card("FAILED", str(summary["failed_executions"]), "Calls recorded as failures"), unsafe_allow_html=True)
    with d:
        st.markdown(metric_card("SUCCESS RATE", f"{summary['success_rate']:.1f}%", "Across recorded executions"), unsafe_allow_html=True)

    st.write("")
    st.markdown("### Recent tool activity")
    if events:
        event_frame = pd.DataFrame(events)
        preferred = [col for col in ["timestamp", "selected_tool", "status", "duration_ms", "request_summary", "error"] if col in event_frame.columns]
        event_frame = event_frame[preferred].rename(columns={
            "timestamp": "Time",
            "selected_tool": "Tool",
            "status": "Status",
            "duration_ms": "Duration (ms)",
            "request_summary": "Request",
            "error": "Error",
        })
        st.dataframe(event_frame, use_container_width=True, hide_index=True)
        if "Duration (ms)" in event_frame.columns and "Tool" in event_frame.columns:
            durations = event_frame.groupby("Tool", as_index=False)["Duration (ms)"].mean().sort_values("Duration (ms)")
            fig = px.bar(durations, x="Duration (ms)", y="Tool", orientation="h", text_auto=".1f", color_discrete_sequence=["#147D78"])
            fig.update_layout(height=max(240, 55 * len(durations)), margin=dict(l=5, r=20, t=15, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#526276"), xaxis=dict(gridcolor="#E9EEF3"), yaxis_title=None)
            st.markdown("### Average execution time by tool")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown("<div class='empty-state'><div class='empty-icon'>◉</div><div class='empty-title'>No agent activity recorded yet</div><div class='empty-copy'>Agent tool calls and their outcomes will appear here.</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# REPORTS
# -----------------------------------------------------------------------------

elif page == "Reports":
    page_header(
        "Reports & exports",
        "Download the Markdown and JSON reports generated by your experiments.",
        "REPORT LIBRARY",
    )
    report_files = sorted(
        [path for path in REPORT_DIR.glob("experiment_*") if path.is_file() and path.suffix.lower() in {".md", ".json"}],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not report_files:
        st.markdown("<div class='empty-state'><div class='empty-icon'>⇩</div><div class='empty-title'>No reports available</div><div class='empty-copy'>Run a tournament to generate your first experiment report.</div></div>", unsafe_allow_html=True)
    else:
        for path in report_files:
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"**{path.name}**")
                    st.caption(f"{path.suffix.upper().replace('.', '')} file · {path.stat().st_size:,} bytes")
                with right:
                    st.download_button(
                        "Download",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime="application/json" if path.suffix.lower() == ".json" else "text/markdown",
                        key=f"download_{path.name}",
                        use_container_width=True,
                    )


# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------

st.markdown(
    "<div class='footer-line'>MODEL ARENA AI &nbsp;·&nbsp; LOCAL-FIRST ML EXPERIMENTATION &nbsp;·&nbsp; BUILT WITH PYTHON, LANGGRAPH AND STREAMLIT</div>",
    unsafe_allow_html=True,
)
