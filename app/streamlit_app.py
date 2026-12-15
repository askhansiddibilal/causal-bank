
"""CAUSAL-BANK interactive causal decision-intelligence dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from causalbank.data.synthetic import generate_synthetic_bank_data  # noqa: E402
from causalbank.uplift.t_learner import TLearner  # noqa: E402
from examples.evaluate_scenario_multiseed import (  # noqa: E402
    calculate_dr_policy_value_stats,
    calculate_paired_policy_difference_stats,
    calculate_propensity,
)

# ============================================================
# CONFIGURATION
# ============================================================

FEATURES = [
    "monthly_income",
    "outstanding_balance",
    "days_past_due",
    "prior_missed_payments",
    "credit_utilization",
]

SCENARIOS = [
    "baseline",
    "weak_effect",
    "strong_heterogeneity",
    "constant_effect",
    "heterogeneous_assignment",
    "moderate_heterogeneity",
    "high_heterogeneity_matched",
]

BG = "#090D16"
PANEL = "#111927"
PANEL_ALT = "#172235"
BORDER = "#29384D"
TEXT = "#F2F5FA"
MUTED = "#9AAABD"
CYAN = "#65D6D0"
VIOLET = "#8B9FE8"
MAGENTA = "#C18BD8"
PINK = "#D99AB8"
CRIMSON = "#E27D89"

st.set_page_config(
    page_title="CAUSAL-BANK | Decision Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg: #090D16;
        --panel: #111927;
        --panel2: #172235;
        --border: #29384D;
        --text: #F2F5FA;
        --muted: #9AAABD;
        --cyan: #65D6D0;
        --violet: #8B9FE8;
        --magenta: #C18BD8;
        --pink: #D99AB8;
        --crimson: #E27D89;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 12% 0%,
                rgba(101, 214, 208, .075),
                transparent 32%
            ),
            radial-gradient(
                ellipse at 88% 8%,
                rgba(139, 159, 232, .075),
                transparent 30%
            ),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stAppViewContainer"] {
        background: transparent;
    }

    [data-testid="stHeader"] {
        background: rgba(9, 13, 22, .92);
        border-bottom: 1px solid rgba(110, 130, 155, .10);
    }

    .main .block-container {
        max-width: 1600px;
        padding-top: 1.8rem;
        padding-bottom: 3.5rem;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text) !important;
        letter-spacing: -.035em;
    }

    p, li {
        color: #C3CDDA;
        line-height: 1.7;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #101927 0%,
            #0C1420 100%
        );
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text) !important;
    }

    [data-testid="stSidebar"] label {
        color: #C6D1DE !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #8293A8;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] {
        width: 100%;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] {
        display: flex;
        flex-direction: column;
        gap: 7px;
        padding: 9px 5px 14px;
        overflow: visible;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label {
        display: flex;
        align-items: center;
        width: 100%;
        min-height: 45px;
        padding: 10px 13px;
        margin: 0;
        border: 1px solid transparent;
        border-radius: 10px;
        background: rgba(255, 255, 255, .018);
        color: #AAB8C9;
        cursor: pointer;
        transition:
            background .18s ease,
            border-color .18s ease,
            color .18s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label:hover {
        background: #1B3445;
        border-color: rgba(101, 214, 208, .45);
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label:has(input:checked) {
        background: #1C4149;
        border-color: #65D6D0;
        color: #E9FFFF;
        box-shadow: inset 3px 0 0 #65D6D0;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label p {
        font-size: .88rem;
        font-weight: 600;
        letter-spacing: -.01em;
        color: inherit;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Brand */

    .brand-mark {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        color: #FFFFFF;
    }

    .brand-mark span {
        color: var(--cyan);
    }

    .sidebar-kicker {
        font-family: 'IBM Plex Mono', monospace;
        color: var(--cyan);
        font-size: .61rem;
        letter-spacing: 1.8px;
        margin-top: 4px;
    }

    /* Hero */

    .hero {
        position: relative;
        overflow: hidden;
        padding: 36px 38px;
        border-radius: 16px;
        border: 1px solid #31445A;
        border-left: 4px solid var(--cyan);
        background: linear-gradient(
            115deg,
            rgba(22, 37, 54, .97),
            rgba(20, 27, 47, .94)
        );
        box-shadow: 0 16px 40px rgba(0, 0, 0, .17);
        margin-bottom: 20px;
    }

    .hero-kicker {
        font-family: 'IBM Plex Mono', monospace;
        color: var(--cyan);
        font-size: .68rem;
        letter-spacing: 2.2px;
        font-weight: 500;
        margin-bottom: 13px;
    }

    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 700;
        letter-spacing: -1.8px;
        color: #FFFFFF !important;
        margin: 0 0 10px;
        line-height: 1.15;
    }

    .hero h1 span {
        color: var(--cyan);
    }

    .hero-subtitle {
        max-width: 800px;
        color: #C2CBE4;
        font-size: .94rem;
        line-height: 1.8;
    }

    .hero-tag {
        display: inline-block;
        margin-top: 19px;
        padding: 6px 11px;
        border: 1px solid rgba(101, 214, 208, .38);
        border-radius: 5px;
        color: var(--cyan);
        background: rgba(101, 214, 208, .07);
        font-family: 'IBM Plex Mono', monospace;
        font-size: .65rem;
        letter-spacing: 1px;
    }

    /* Notices and section headings */

    .notice {
        background: rgba(101, 214, 208, .055);
        border: 1px solid rgba(101, 214, 208, .25);
        border-left: 3px solid var(--cyan);
        padding: 15px 18px;
        border-radius: 9px;
        color: #D5DEF3;
        font-size: .84rem;
        line-height: 1.75;
        margin-bottom: 1.4rem;
    }

    .notice strong {
        color: var(--cyan);
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: 1px;
    }

    .eyebrow {
        color: var(--cyan);
        font-family: 'IBM Plex Mono', monospace;
        font-size: .67rem;
        letter-spacing: 2px;
        font-weight: 500;
        margin-bottom: 6px;
    }

    .section-description {
        color: var(--muted);
        font-size: .87rem;
        margin-top: -8px;
        margin-bottom: 20px;
    }

    /* Metrics */

    [data-testid="stMetric"] {
        min-height: 118px;
        padding: 18px;
        border-radius: 13px;
        background: linear-gradient(
            145deg,
            rgba(23, 34, 53, .96),
            rgba(16, 25, 39, .96)
        );
        border: 1px solid var(--border);
        box-shadow: 0 10px 28px rgba(0, 0, 0, .12);
        transition: border-color .18s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: rgba(101, 214, 208, .38);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: .76rem;
        font-weight: 600;
        letter-spacing: .035em;
    }

    [data-testid="stMetricValue"] {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        letter-spacing: -.045em;
        color: var(--text) !important;
    }

    [data-testid="stMetricDelta"] {
        color: var(--cyan) !important;
    }

    /* Tables and charts */

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 11px;
        overflow: hidden;
        background: var(--panel);
    }

    [data-testid="stPlotlyChart"] {
        background: rgba(17, 25, 39, .72);
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 8px;
        box-shadow: 0 9px 25px rgba(0, 0, 0, .10);
    }

    /* Inputs */

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
        background: #141F2F;
        border-color: #35465D;
        border-radius: 9px;
    }

    [data-baseweb="slider"] [role="slider"] {
        background: var(--cyan);
        border-color: var(--cyan);
        box-shadow: 0 0 0 4px rgba(101, 214, 208, .12);
    }

    /* Buttons */

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        border-radius: 9px;
        border: 1px solid rgba(101, 214, 208, .42);
        background: linear-gradient(110deg, #183B43, #263650);
        color: var(--text);
        font-weight: 650;
        transition:
            background .18s ease,
            border-color .18s ease;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
        background: #244651;
        border-color: var(--cyan);
        color: #FFFFFF;
    }

    /* Other components */

    [data-testid="stExpander"] {
        background: rgba(17, 25, 39, .72);
        border: 1px solid var(--border);
        border-radius: 11px;
    }

    [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }

    [data-baseweb="tab"] {
        color: #AEB9D5;
        border-radius: 8px;
    }

    hr {
        border-color: var(--border) !important;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }

    .mono, .footer-line {
        font-family: 'IBM Plex Mono', monospace;
    }

    .footer-line {
        color: #8293A8;
        font-size: .67rem;
        letter-spacing: .045em;
    }



    /* ========================================================
       CAUSAL-BANK — SIGNATURE FINTECH DESIGN SYSTEM
       ======================================================== */

    :root {
        --bg: #080D1B;
        --panel: #111C32;
        --panel-raised: #192943;
        --border: #344968;
        --text: #F5F7FF;
        --muted: #A8B8D1;
        --cyan: #42E8D0;
        --violet: #A58BFF;
        --coral: #FF829B;
        --amber: #FFC66E;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 8% 4%, rgba(36, 218, 203, .15), transparent 32%),
            radial-gradient(
                ellipse at 92% 12%,
                rgba(143, 103, 255, .17),
                transparent 35%
            ),
            radial-gradient(
                ellipse at 55% 100%,
                rgba(255, 105, 151, .07),
                transparent 38%
            ),
            var(--bg);
        color: var(--text);
    }

    .main .block-container {
        max-width: 1500px;
        padding: 2.4rem 3rem 3rem;
    }

    /* HERO */

    .hero {
        position: relative;
        overflow: hidden;
        padding: 48px 50px;
        border-radius: 20px;
        background:
            radial-gradient(ellipse at 85% 5%, rgba(165,139,255,.30), transparent 42%),
            radial-gradient(ellipse at 5% 100%, rgba(66,232,208,.20), transparent 45%),
            linear-gradient(120deg, #142B45 0%, #192344 58%, #29234A 100%);
        border: 1px solid rgba(135, 174, 220, .38);
        border-left: 5px solid var(--cyan);
        box-shadow: 0 24px 65px rgba(0,0,0,.30);
    }

    .hero-kicker, .eyebrow {
        color: var(--cyan);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .19em;
        text-transform: uppercase;
    }

    .hero h1 {
        color: #FFFFFF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.5rem, 4vw, 3.8rem);
        font-weight: 800;
        letter-spacing: -.065em;
        line-height: 1.08;
        margin: 20px 0 15px;
    }

    .hero h1 span {
        color: var(--cyan);
        text-shadow: 0 0 32px rgba(66,232,208,.28);
    }

    .hero-subtitle {
        max-width: 760px;
        color: #C3D1E8;
        font-size: 1.04rem;
        line-height: 1.8;
    }

    .hero-tag {
        display: inline-block;
        margin-top: 25px;
        padding: 9px 14px;
        border: 1px solid rgba(165,139,255,.55);
        border-radius: 7px;
        background: rgba(165,139,255,.13);
        color: #D1C5FF;
        font-family: 'IBM Plex Mono', monospace;
        font-size: .68rem;
        font-weight: 600;
        letter-spacing: .08em;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101D34 0%, #0A1325 100%);
        border-right: 1px solid #344968;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        min-height: 49px;
        padding: 12px 15px;
        border: 1px solid transparent;
        border-radius: 11px;
        color: #C2D0E5;
        transition: background .18s ease, border-color .18s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label:hover {
        background: rgba(66,232,208,.09);
        border-color: rgba(66,232,208,.35);
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(105deg, rgba(25,103,105,.75), rgba(77,57,133,.72));
        border: 1px solid rgba(66,232,208,.75);
        box-shadow: inset 3px 0 0 var(--cyan), 0 5px 22px rgba(66,232,208,.10);
        color: #FFFFFF;
        font-weight: 800;
    }

    /* METRIC CARDS */

    [data-testid="stMetric"] {
        min-height: 132px;
        padding: 23px 22px;
        border: 1px solid #3A5274;
        border-top: 3px solid var(--cyan);
        border-radius: 15px;
        background: linear-gradient(145deg, #1A344A, #111D33 78%);
        box-shadow: 0 12px 30px rgba(0,0,0,.22);
        transition: transform .2s ease, border-color .2s ease;
    }

    [data-testid="stHorizontalBlock"] > div[data-testid="column"]
    :nth-child(2) [data-testid="stMetric"] {
        border-top-color: var(--violet);
        background: linear-gradient(145deg, #302B53, #151D35 78%);
    }

    [data-testid="stHorizontalBlock"] > div[data-testid="column"]
    :nth-child(3) [data-testid="stMetric"] {
        border-top-color: var(--coral);
        background: linear-gradient(145deg, #422A45, #191D35 78%);
    }

    [data-testid="stHorizontalBlock"] > div[data-testid="column"]
    :nth-child(4) [data-testid="stMetric"] {
        border-top-color: var(--amber);
        background: linear-gradient(145deg, #443747, #1B2136 78%);
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: var(--cyan);
    }

    [data-testid="stMetricLabel"] {
        color: #C3D1E7 !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -.045em;
    }

    [data-testid="stMetricDelta"] {
        font-weight: 700;
    }

    /* CHARTS AND DATA */

    [data-testid="stPlotlyChart"] {
        overflow: hidden;
        padding: 8px;
        border: 1px solid #3A5274;
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(24,40,65,.94), rgba(14,25,44,.96));
        box-shadow: 0 15px 35px rgba(0,0,0,.22);
    }

    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid #3A5274;
        border-radius: 13px;
    }

    [data-testid="stExpander"] {
        border: 1px solid #3A5274;
        border-radius: 12px;
        background: rgba(20,34,57,.88);
    }

    /* BUTTONS AND INPUTS */

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        min-height: 43px;
        border: 1px solid rgba(66,232,208,.65);
        border-radius: 10px;
        background: linear-gradient(105deg, #176A70, #51418C);
        color: #FFFFFF;
        font-weight: 750;
        box-shadow: 0 6px 20px rgba(30,180,175,.12);
        transition: transform .18s ease, box-shadow .18s ease;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
        transform: translateY(-2px);
        border-color: var(--cyan);
        background: linear-gradient(105deg, #21878B, #6753A8);
        box-shadow: 0 9px 25px rgba(66,232,208,.20);
        color: #FFFFFF;
    }

    [data-baseweb="tab-list"] {
        gap: 9px;
        background: transparent;
    }

    [data-baseweb="tab"] {
        border-radius: 9px;
        color: #B7C5DB;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        color: var(--cyan);
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] {
        border-radius: 9px;
    }

    /* NOTICES, HEADINGS AND FOOTER */

    .notice {
        padding: 15px 18px;
        border: 1px solid rgba(66,232,208,.40);
        border-left: 4px solid var(--cyan);
        border-radius: 10px;
        background: linear-gradient(100deg, rgba(26,92,93,.30), rgba(63,49,112,.25));
    }

    .section-description {
        max-width: 850px;
        color: var(--muted);
        line-height: 1.8;
    }

    .main h2, .main h3 {
        color: #F5F7FF;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 750;
        letter-spacing: -.035em;
    }

    hr {
        border-color: #344968 !important;
        margin-top: 1.7rem;
        margin-bottom: 1.7rem;
    }

    .mono, .footer-line {
        font-family: 'IBM Plex Mono', monospace;
    }

    .footer-line {
        padding-top: 17px;
        border-top: 1px solid #344968;
        color: #91A5C1;
        font-size: .68rem;
        letter-spacing: .045em;
        line-height: 1.8;
    }

    @media (max-width: 900px) {
        .main .block-container {
            padding: 1.4rem 1.1rem 2rem;
        }

        .hero {
            padding: 30px 25px;
        }
    }

@media (prefers-reduced-motion: reduce) {
        [data-testid="stSidebar"] [data-testid="stRadio"] label,
        [data-testid="stMetric"],
        [data-testid="stButton"] button {
            transition: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PLOTLY HELPERS
# ============================================================

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def style_chart(fig, height=390):
    """Apply the CAUSAL-BANK chart theme."""

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": "Inter, Arial, sans-serif",
            "color": "#C3CDDA",
            "size": 12,
        },
        title_font={
            "family": "Space Grotesk, sans-serif",
            "size": 16,
            "color": TEXT,
        },
        margin={"l": 40, "r": 25, "t": 55, "b": 45},
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#C3CDDA"},
        },
        hoverlabel={
            "bgcolor": PANEL_ALT,
            "bordercolor": CYAN,
            "font": {"color": "#FFFFFF"},
        },
        xaxis={
            "gridcolor": "rgba(130,145,160,.13)",
            "zerolinecolor": "rgba(101,214,208,.32)",
            "linecolor": BORDER,
            "ticks": "outside",
        },
        yaxis={
            "gridcolor": "rgba(130,145,160,.13)",
            "zerolinecolor": "rgba(101,214,208,.32)",
            "linecolor": BORDER,
            "ticks": "outside",
        },
    )
    return fig


def show_chart(fig, height=390):
    """Display an interactive chart with consistent styling."""

    st.plotly_chart(
        style_chart(fig, height=height),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )


def section_heading(eyebrow, title, description=None):
    """Render a consistent section heading."""

    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"## {title}")

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True,
        )


def add_zero_line(fig, axis="x"):
    """Add a zero-reference line to a chart."""

    if axis == "x":
        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color=CYAN,
            opacity=0.9,
        )
    else:
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color=CYAN,
            opacity=0.9,
        )


# ============================================================
# DATA GENERATION AND MODEL TRAINING
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(n_customers, seed, scenario):
    """Generate and cache a synthetic banking dataset."""

    return generate_synthetic_bank_data(
        n_customers=n_customers,
        random_state=seed,
        scenario=scenario,
    )


@st.cache_resource(show_spinner="Training the T-Learner...")
def train_model(n_customers, seed, scenario):
    """Train a T-Learner and evaluate ITE accuracy on held-out data."""

    data = load_data(n_customers, seed, scenario)

    train_data, test_data = train_test_split(
        data,
        test_size=0.25,
        random_state=seed,
        stratify=data["treatment"],
    )

    model = TLearner()
    model.fit(
        train_data[FEATURES],
        train_data["treatment"],
        train_data["repaid_30d"],
    )

    predictions = model.predict_potential_outcomes(test_data[FEATURES])

    results = test_data.copy()
    results["predicted_control"] = predictions["mu_0"]
    results["predicted_intervention"] = predictions["mu_1"]
    results["predicted_uplift"] = (
        results["predicted_intervention"]
        - results["predicted_control"]
    )

    # Synthetic ground truth is used only for held-out benchmarking.
    # It is never supplied to the model or used for policy selection.
    mae = mean_absolute_error(
        results["true_ite"],
        results["predicted_uplift"],
    )
    rmse = np.sqrt(
        mean_squared_error(
            results["true_ite"],
            results["predicted_uplift"],
        )
    )

    return results, mae, rmse, len(train_data)


# ============================================================
# SIDEBAR AND EXPERIMENT CONTROLS
# ============================================================

st.sidebar.markdown(
    '<div class="brand-mark">◈ CAUSAL<span>·</span>BANK</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<div class="sidebar-kicker">'
    'CAUSAL RESEARCH / INTELLIGENCE'
    '</div>',
    unsafe_allow_html=True,
)
st.sidebar.divider()

nav_labels = {
    "Overview": "⌂   Overview",
    "Uplift Analysis": "⌁   Uplift Analysis",
    "Intervention Targeting": "◎   Intervention Targeting",
    "Policy Evaluation": "▤   Policy Evaluation",
    "Customer Explorer": "♙   Customer Explorer",
    "Methodology": "◈   Methodology",
}

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Dashboard sections",
    list(nav_labels.keys()),
    format_func=lambda option: nav_labels[option],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("### Experiment controls")

scenario = st.sidebar.selectbox(
    "Synthetic scenario",
    SCENARIOS,
    index=0,
)

n_customers = st.sidebar.select_slider(
    "Synthetic customers",
    options=[1000, 2500, 5000, 7500, 10000],
    value=5000,
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=1,
    max_value=100000,
    value=42,
    step=1,
)

targeting_fraction = st.sidebar.slider(
    "Intervention capacity",
    min_value=10,
    max_value=50,
    value=30,
    step=5,
)

if st.sidebar.button("Refresh experiment", use_container_width=True):
    load_data.clear()
    train_model.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="sidebar-kicker">SYSTEM STATUS</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("CAUSAL-BANK v0.1.0")
st.sidebar.caption("Synthetic data only")
st.sidebar.caption("Research prototype")


# ============================================================
# MAIN HERO
# ============================================================

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-kicker">
            CAUSAL-BANK / RESEARCH & DECISION INTELLIGENCE
            &nbsp;·&nbsp; {page.upper()}
        </div>
        <h1>
            Supportive Repayment
            <span> Intelligence.</span>
        </h1>
        <div class="hero-subtitle">
            Causal analysis of repayment interventions, treatment-effect
            heterogeneity, and capacity-constrained customer support.
        </div>
        <div class="hero-tag">
            ◈ RESEARCH PROTOTYPE / SYNTHETIC DATA ONLY
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="notice">
        <strong>◈ SYNTHETIC RESEARCH ENVIRONMENT</strong><br>
        This application uses entirely synthetic banking data.
        Predictions are experimental estimates, not recommendations
        for real customer decisions or credit decisions.
    </div>
    """,
    unsafe_allow_html=True,
)


# MODEL EXECUTION
# ============================================================

with st.spinner("Preparing synthetic experiment and fitting model..."):
    results, uplift_mae, uplift_rmse, train_size = train_model(
        int(n_customers),
        int(seed),
        scenario,
    )

test_size = len(results)

target_count = max(
    1,
    int(np.ceil(test_size * targeting_fraction / 100)),
)

ranked = results.sort_values(
    "predicted_uplift",
    ascending=False,
).copy()

ranked["targeted"] = False
ranked.iloc[
    :target_count,
    ranked.columns.get_loc("targeted"),
] = True

targeted = ranked.loc[ranked["targeted"]].copy()


# ============================================================
# DOUBLY ROBUST POLICY EVALUATION
# ============================================================

potential_outcomes = results[
    ["predicted_control", "predicted_intervention"]
].rename(
    columns={
        "predicted_control": "mu_0",
        "predicted_intervention": "mu_1",
    }
)

test_propensity = calculate_propensity(results, scenario)

model_policy = np.zeros(test_size, dtype=int)
model_indices = np.argsort(
    results["predicted_uplift"].to_numpy()
)[-target_count:]
model_policy[model_indices] = 1

random_policy = np.zeros(test_size, dtype=int)
rng = np.random.default_rng(int(seed) + 1_000_003)

random_indices = rng.choice(
    test_size,
    size=target_count,
    replace=False,
)
random_policy[random_indices] = 1

none_policy = np.zeros(test_size, dtype=int)
all_policy = np.ones(test_size, dtype=int)

policies = {
    "Model targeting": model_policy,
    "Random targeting": random_policy,
    "Treat none": none_policy,
    "Treat all": all_policy,
}

policy_stats = {
    name: calculate_dr_policy_value_stats(
        policy=policy,
        potential_outcomes=potential_outcomes,
        treatment=results["treatment"],
        outcome=results["repaid_30d"],
        propensity=test_propensity,
    )
    for name, policy in policies.items()
}

paired_comparisons = {
    name: calculate_paired_policy_difference_stats(
        policy_a=model_policy,
        policy_b=policy,
        potential_outcomes=potential_outcomes,
        treatment=results["treatment"],
        outcome=results["repaid_30d"],
        propensity=test_propensity,
    )
    for name, policy in {
        "Random targeting": random_policy,
        "Treat none": none_policy,
        "Treat all": all_policy,
    }.items()
}


# ============================================================
# REUSABLE DISPLAY DATA
# ============================================================

policy_rows = []

for policy_name, stats in policy_stats.items():
    policy_rows.append(
        {
            "Policy": policy_name,
            "Intervention rate": f"{policies[policy_name].mean():.1%}",
            "Estimated policy value": f"{stats['value']:.4f}",
            "95% CI lower": f"{stats['ci_lower']:.4f}",
            "95% CI upper": f"{stats['ci_upper']:.4f}",
        }
    )

comparison_rows = []

for comparison_name, stats in paired_comparisons.items():
    comparison_rows.append(
        {
            "Comparison": f"Model vs {comparison_name}",
            "Value difference": f"{stats['value_difference']:.4f}",
            "95% CI lower": f"{stats['ci_lower']:.4f}",
            "95% CI upper": f"{stats['ci_upper']:.4f}",
        }
    )

display_columns = [
    "customer_id",
    "monthly_income",
    "outstanding_balance",
    "days_past_due",
    "prior_missed_payments",
    "credit_utilization",
    "predicted_control",
    "predicted_intervention",
    "predicted_uplift",
]

display_data = targeted[display_columns].head(25).copy()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    section_heading(
        "01 / EXPERIMENT SNAPSHOT",
        "Research overview",
        "A live view of the current synthetic experiment and model outputs.",
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Synthetic customers", f"{int(n_customers):,}")
    with col2:
        st.metric("Training observations", f"{train_size:,}")
    with col3:
        st.metric("Held-out observations", f"{test_size:,}")
    with col4:
        st.metric("Targeting capacity", f"{targeting_fraction}%")

    st.divider()

    section_heading(
        "02 / MODEL PERFORMANCE",
        "Uplift model diagnostics",
        "Held-out ITE accuracy and average estimated treatment effect.",
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("ITE prediction MAE", f"{uplift_mae:.4f}")
    with metric2:
        st.metric("ITE prediction RMSE", f"{uplift_rmse:.4f}")
    with metric3:
        st.metric(
            "Mean predicted uplift",
            f"{results['predicted_uplift'].mean():.4f}",
        )

    st.caption(
        "ITE accuracy is evaluated against synthetic ground truth on held-out "
        "customers only. It is not evidence of real-world performance."
    )

    st.divider()

    section_heading(
        "03 / TREATMENT EFFECTS",
        "Treatment-effect distribution",
        "Explore the distribution of individual predicted uplift estimates.",
    )

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=results["predicted_uplift"],
            nbinsx=30,
            marker={
                "color": "#43E5D2",
                "line": {"color": "#B4FFF5", "width": 1.1},
            },
            opacity=0.92,
            name="Predicted uplift",
            hovertemplate=(
                "Predicted uplift: %{x:.4f}<br>"
                "Customers: %{y}<extra></extra>"
            ),
        )
    )
    add_zero_line(fig)
    fig.update_layout(
        title="Distribution of predicted individual treatment effects",
        xaxis_title="Predicted uplift",
        yaxis_title="Number of customers",
        bargap=0.06,
    )
    show_chart(fig, height=410)

    overview_left, overview_right = st.columns(2)

    with overview_left:
        st.markdown("#### Potential repayment probabilities")

        control_mean = results["predicted_control"].mean()
        intervention_mean = results["predicted_intervention"].mean()

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Without intervention", "With intervention"],
                y=[control_mean, intervention_mean],
                marker={
                    "color": ["#A394FF", "#43E5D2"],
                    "line": {
                        "color": ["#D0C8FF", "#B4FFF5"],
                        "width": 1.5,
                    },
                },
                text=[
                    f"{control_mean:.3f}",
                    f"{intervention_mean:.3f}",
                ],
                textposition="outside",
                hovertemplate=(
                    "%{x}<br>Probability: %{y:.4f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            yaxis_title="Average predicted repayment probability",
            yaxis_tickformat=".0%",
            showlegend=False,
        )
        show_chart(fig, height=330)

    with overview_right:
        st.markdown("#### Targeting summary")

        selected_count = target_count
        remaining_count = test_size - selected_count

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=[selected_count],
                y=["Target allocation"],
                orientation="h",
                name="Selected",
                marker_color="#43E5D2",
                text=[f"{selected_count:,}"],
                textposition="inside",
                hovertemplate=(
                    "Selected: %{x:,} customers<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                x=[remaining_count],
                y=["Target allocation"],
                orientation="h",
                name="Not selected",
                marker_color="#8E83D9",
                text=[f"{remaining_count:,}"],
                textposition="inside",
                hovertemplate=(
                    "Not selected: %{x:,} customers<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            barmode="stack",
            showlegend=True,
            legend={"orientation": "h", "y": -0.45, "x": 0},
            xaxis_title="Number of customers",
            yaxis={"visible": False},
            margin={"l": 10, "r": 15, "t": 25, "b": 65},
        )
        show_chart(fig, height=230)

        st.caption(
            f"{selected_count:,} selected · "
            f"{remaining_count:,} not selected · "
            f"{targeting_fraction}% targeting capacity"
        )

    st.divider()
    st.markdown("#### Current experiment")

    experiment_info = pd.DataFrame(
        {
            "Setting": [
                "Synthetic scenario",
                "Random seed",
                "Synthetic population",
                "Train/test split",
                "Targeting capacity",
                "Estimator",
            ],
            "Value": [
                scenario,
                str(seed),
                f"{int(n_customers):,}",
                "75% / 25%",
                f"{targeting_fraction}%",
                "Random Forest T-Learner",
            ],
        }
    )

    st.dataframe(
        experiment_info,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# UPLIFT ANALYSIS
# ============================================================

elif page == "Uplift Analysis":
    section_heading(
        "02 / TREATMENT EFFECT ESTIMATION",
        "Uplift analysis",
        "Explore estimated customer-level treatment effects and potential outcomes.",
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Mean predicted uplift",
            f"{results['predicted_uplift'].mean():.4f}",
        )
    with metric2:
        st.metric(
            "Positive predicted uplift",
            f"{(results['predicted_uplift'] > 0).mean():.1%}",
        )
    with metric3:
        st.metric(
            "Negative predicted uplift",
            f"{(results['predicted_uplift'] < 0).mean():.1%}",
        )

    st.divider()
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("#### Individual uplift distribution")

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=results["predicted_uplift"],
                nbinsx=35,
                marker_color=VIOLET,
                opacity=0.92,
                name="Customers",
                hovertemplate=(
                    "Uplift: %{x:.4f}<br>Count: %{y}<extra></extra>"
                ),
            )
        )
        add_zero_line(fig)
        fig.update_layout(
            xaxis_title="Predicted individual uplift",
            yaxis_title="Customer count",
            bargap=0.05,
        )
        show_chart(fig)

    with chart_right:
        st.markdown("#### Potential outcome comparison")

        control_mean = results["predicted_control"].mean()
        intervention_mean = results["predicted_intervention"].mean()

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Control", "Intervention"],
                y=[control_mean, intervention_mean],
                marker_color=[CYAN, MAGENTA],
                text=[
                    f"{control_mean:.4f}",
                    f"{intervention_mean:.4f}",
                ],
                textposition="outside",
                hovertemplate=(
                    "%{x}<br>Probability: %{y:.4f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            yaxis_title="Average predicted repayment probability",
            yaxis_tickformat=".0%",
            showlegend=False,
        )
        show_chart(fig)

    st.divider()
    st.markdown("#### Uplift by customer financial characteristics")

    feature_choice = st.selectbox(
        "Choose a customer characteristic",
        FEATURES,
        format_func=lambda value: value.replace("_", " ").title(),
    )

    scatter_data = results.copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scatter_data[feature_choice],
            y=scatter_data["predicted_uplift"],
            mode="markers",
            marker={
                "size": 7,
                "color": scatter_data["predicted_uplift"],
                "colorscale": [
                    [0, CRIMSON],
                    [0.5, "#656B8B"],
                    [1, CYAN],
                ],
                "showscale": True,
                "colorbar": {"title": "Uplift"},
                "opacity": 0.78,
                "line": {"width": 0.3, "color": "#FFFFFF"},
            },
            customdata=scatter_data[
                [
                    "customer_id",
                    "predicted_control",
                    "predicted_intervention",
                ]
            ].to_numpy(),
            hovertemplate=(
                "Customer: %{customdata[0]}<br>"
                "Characteristic: %{x}<br>"
                "Predicted uplift: %{y:.4f}<br>"
                "Control: %{customdata[1]:.4f}<br>"
                "Intervention: %{customdata[2]:.4f}"
                "<extra></extra>"
            ),
        )
    )

    add_zero_line(fig, axis="y")
    fig.update_layout(
        xaxis_title=feature_choice.replace("_", " ").title(),
        yaxis_title="Predicted uplift",
    )
    show_chart(fig, height=460)

    st.caption(
        "These are model-estimated conditional effects, not observed "
        "customer-level causal outcomes."
    )


# ============================================================
# INTERVENTION TARGETING
# ============================================================

elif page == "Intervention Targeting":
    section_heading(
        "03 / CAPACITY-CONSTRAINED SELECTION",
        "Intervention targeting",
        "Customers are ranked by predicted uplift within the configured capacity.",
    )

    target1, target2, target3 = st.columns(3)

    with target1:
        st.metric("Customers selected", f"{target_count:,}")
    with target2:
        st.metric(
            "Mean uplift — selected",
            f"{targeted['predicted_uplift'].mean():.4f}",
        )
    with target3:
        st.metric(
            "Mean uplift — all customers",
            f"{results['predicted_uplift'].mean():.4f}",
        )

    st.divider()
    st.markdown("#### Targeting distribution")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=ranked.loc[
                ranked["targeted"],
                "predicted_uplift",
            ],
            nbinsx=25,
            name="Selected",
            marker_color=MAGENTA,
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=ranked.loc[
                ~ranked["targeted"],
                "predicted_uplift",
            ],
            nbinsx=25,
            name="Not selected",
            marker_color=CYAN,
            opacity=0.55,
        )
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Predicted uplift",
        yaxis_title="Customer count",
    )
    show_chart(fig)

    st.divider()
    st.markdown("#### Financial characteristics and predicted uplift")

    fig = go.Figure()

    for is_targeted, label, color in [
        (True, "Selected", MAGENTA),
        (False, "Not selected", CYAN),
    ]:
        subset = ranked.loc[ranked["targeted"] == is_targeted]

        fig.add_trace(
            go.Scatter(
                x=subset["monthly_income"],
                y=subset["predicted_uplift"],
                mode="markers",
                name=label,
                marker={
                    "color": color,
                    "size": 7,
                    "opacity": 0.72,
                },
                customdata=subset[
                    [
                        "customer_id",
                        "outstanding_balance",
                        "days_past_due",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "Customer: %{customdata[0]}<br>"
                    "Monthly income: ₹%{x:,.2f}<br>"
                    "Predicted uplift: %{y:.4f}<br>"
                    "Outstanding balance: ₹%{customdata[1]:,.2f}<br>"
                    "Days past due: %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        xaxis_title="Monthly income (₹)",
        yaxis_title="Predicted uplift",
    )
    show_chart(fig, height=440)

    st.divider()
    st.markdown("#### Highest-ranked synthetic customers")

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True,
        column_config={
            "monthly_income": st.column_config.NumberColumn(
                "Monthly income",
                format="₹%.2f",
            ),
            "outstanding_balance": st.column_config.NumberColumn(
                "Outstanding balance",
                format="₹%.2f",
            ),
            "credit_utilization": st.column_config.NumberColumn(
                "Credit utilization",
                format="%.3f",
            ),
            "predicted_control": st.column_config.NumberColumn(
                "Predicted repayment — control",
                format="%.3f",
            ),
            "predicted_intervention": st.column_config.NumberColumn(
                "Predicted repayment — intervention",
                format="%.3f",
            ),
            "predicted_uplift": st.column_config.NumberColumn(
                "Predicted uplift",
                format="%.4f",
            ),
        },
    )

    st.caption(
        "Selection is based only on predicted uplift. No adverse "
        "credit decisions are made or supported by this application."
    )


# ============================================================
# POLICY EVALUATION
# ============================================================

elif page == "Policy Evaluation":
    section_heading(
        "04 / OFF-POLICY EVALUATION",
        "Doubly robust policy evaluation",
        "Compare intervention policies using held-out doubly robust estimates.",
    )

    st.markdown("#### Estimated policy values")

    fig = go.Figure()

    policy_colors = {
        "Model targeting": VIOLET,
        "Random targeting": CYAN,
        "Treat none": MAGENTA,
        "Treat all": CRIMSON,
    }

    for policy_name, stats in policy_stats.items():
        fig.add_trace(
            go.Scatter(
                x=[stats["value"]],
                y=[policy_name],
                mode="markers",
                name=policy_name,
                marker={
                    "size": 16,
                    "color": policy_colors[policy_name],
                    "line": {"width": 1, "color": "#FFFFFF"},
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [
                        stats["ci_upper"] - stats["value"]
                    ],
                    "arrayminus": [
                        stats["value"] - stats["ci_lower"]
                    ],
                    "color": "#D8E2F5",
                    "thickness": 2,
                    "width": 7,
                },
                hovertemplate=(
                    "%{y}<br>Policy value: %{x:.4f}<br><extra></extra>"
                ),
            )
        )

    fig.update_layout(
        xaxis_title="Estimated policy value",
        yaxis_title="",
        showlegend=False,
    )
    show_chart(fig, height=370)

    st.caption(
        "Horizontal error bars show 95% confidence intervals. "
        "Policy values are estimated on held-out synthetic observations."
    )

    st.dataframe(
        pd.DataFrame(policy_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Paired policy comparisons")

    fig = go.Figure()

    for comparison_name, stats in paired_comparisons.items():
        difference = stats["value_difference"]

        fig.add_trace(
            go.Scatter(
                x=[difference],
                y=[comparison_name],
                mode="markers",
                marker={
                    "size": 15,
                    "color": CYAN if difference >= 0 else CRIMSON,
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [
                        stats["ci_upper"] - difference
                    ],
                    "arrayminus": [
                        difference - stats["ci_lower"]
                    ],
                    "color": "#D8E2F5",
                    "thickness": 2,
                    "width": 7,
                },
                hovertemplate=(
                    "%{y}<br>Value difference: %{x:.4f}"
                    "<br><extra></extra>"
                ),
                showlegend=False,
            )
        )

    add_zero_line(fig)
    fig.update_layout(
        xaxis_title="Model policy value minus comparison policy value",
        yaxis_title="",
    )
    show_chart(fig, height=370)

    st.dataframe(
        pd.DataFrame(comparison_rows),
        use_container_width=True,
        hide_index=True,
    )

    random_comparison = paired_comparisons["Random targeting"]

    if random_comparison["ci_lower"] > 0:
        st.success(
            "The model policy has a positive estimated value difference "
            "over random targeting, with a 95% confidence interval "
            "above zero."
        )
    elif random_comparison["ci_upper"] < 0:
        st.warning(
            "The model policy has a lower estimated value than random "
            "targeting in this evaluation; the 95% confidence interval "
            "is below zero."
        )
    else:
        st.info(
            "The 95% confidence interval for model versus random targeting "
            "includes zero. There is no conclusive evidence that model "
            "targeting outperforms random targeting at this capacity."
        )

    st.caption(
        "Treat-none and treat-all are reference benchmarks at 0% and 100% "
        "intervention capacity. They are not equal-capacity comparisons."
    )


# ============================================================
# CUSTOMER EXPLORER
# ============================================================

elif page == "Customer Explorer":
    section_heading(
        "05 / INDIVIDUAL-LEVEL MODEL OUTPUT",
        "Customer explorer",
        "Inspect potential outcomes and uplift for a synthetic customer.",
    )

    selected_customer = st.selectbox(
        "Select a synthetic customer",
        ranked["customer_id"].tolist(),
    )

    customer = ranked.loc[
        ranked["customer_id"] == selected_customer
    ].iloc[0]

    customer1, customer2, customer3 = st.columns(3)

    with customer1:
        st.metric(
            "Repayment without intervention",
            f"{customer['predicted_control']:.1%}",
        )
    with customer2:
        st.metric(
            "Repayment with intervention",
            f"{customer['predicted_intervention']:.1%}",
        )
    with customer3:
        st.metric(
            "Estimated treatment uplift",
            f"{customer['predicted_uplift']:+.2%}",
        )

    st.divider()
    st.markdown("#### Potential outcomes")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Without intervention", "With intervention"],
            y=[
                customer["predicted_control"],
                customer["predicted_intervention"],
            ],
            marker_color=[CYAN, MAGENTA],
            text=[
                f"{customer['predicted_control']:.2%}",
                f"{customer['predicted_intervention']:.2%}",
            ],
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Probability: %{y:.4f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        yaxis_title="Predicted repayment probability",
        yaxis_tickformat=".0%",
        showlegend=False,
    )
    show_chart(fig, height=330)

    st.divider()
    st.markdown("#### Customer characteristics")

    details1, details2, details3 = st.columns(3)

    with details1:
        st.write(f"**Customer ID:** {customer['customer_id']}")
        st.write(f"**Monthly income:** ₹{customer['monthly_income']:,.2f}")
        st.write(
            f"**Outstanding balance:** "
            f"₹{customer['outstanding_balance']:,.2f}"
        )

    with details2:
        st.write(f"**Days past due:** {customer['days_past_due']}")
        st.write(
            f"**Previous missed payments:** "
            f"{customer['prior_missed_payments']}"
        )

    with details3:
        st.write(
            f"**Credit utilization:** "
            f"{customer['credit_utilization']:.1%}"
        )
        st.write(
            f"**Selected by targeting policy:** "
            f"{'Yes' if customer['targeted'] else 'No'}"
        )

    st.info(
        "These values are model predictions for a synthetic customer. "
        "They are not observed individual causal effects or guaranteed outcomes."
    )


# ============================================================
# METHODOLOGY
# ============================================================

elif page == "Methodology":
    section_heading(
        "06 / RESEARCH DESIGN",
        "Methodology and interpretation",
        "The experimental design, estimator and limitations behind this dashboard.",
    )

    st.markdown("#### Estimation pipeline")

    pipeline = [
        (
            "01",
            "Synthetic data generation",
            "Generate a controlled synthetic banking scenario.",
        ),
        (
            "02",
            "Train/test separation",
            "Split observations into training and held-out data.",
        ),
        (
            "03",
            "T-Learner estimation",
            "Fit separate outcome models for control and intervention groups.",
        ),
        (
            "04",
            "Uplift prediction",
            "Estimate individual differences between potential outcomes.",
        ),
        (
            "05",
            "Capacity-constrained selection",
            "Rank customers by predicted uplift and select the configured share.",
        ),
        (
            "06",
            "Policy evaluation",
            "Estimate policy values with doubly robust evaluation.",
        ),
    ]

    for number, title, description in pipeline:
        with st.container(border=True):
            step_col, text_col = st.columns([0.65, 5])

            with step_col:
                st.markdown(
                    f"### <span style='color:{CYAN}'>{number}</span>",
                    unsafe_allow_html=True,
                )

            with text_col:
                st.markdown(f"**{title}**")
                st.caption(description)

    st.divider()
    st.markdown("#### Current experiment settings")

    settings = pd.DataFrame(
        {
            "Parameter": [
                "Estimator",
                "Base learner",
                "Training fraction",
                "Test fraction",
                "Targeting rule",
                "Policy evaluation",
                "Ground-truth usage",
                "Data scope",
            ],
            "Configuration": [
                "T-Learner",
                "Random Forest",
                "75%",
                "25%",
                "Rank by predicted uplift",
                "Doubly robust policy value",
                "Held-out ITE benchmarking only",
                "Synthetic banking data",
            ],
        }
    )

    st.dataframe(
        settings,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Interpretation and limitations")

    st.markdown(
        """
        - **Causal question:** Which customers may improve repayment
          because of a supportive intervention?
        - **Estimator:** A Random Forest T-Learner fits separate
          outcome models for control and intervention groups.
        - **Ground truth:** Synthetic `true_ite` is used only for
          held-out evaluation metrics. It is never used as a model feature
          or for policy selection.
        - **Policy evaluation:** Doubly robust estimates compare
          model targeting with random targeting and reference policies.
        - **Uncertainty:** Confidence intervals should be interpreted
          alongside point estimates. Intervals containing zero do not
          establish superiority.
        - **Capacity:** Treat-none and treat-all are benchmarks at
          different intervention rates, not equal-capacity comparisons.
        - **Scope:** The application uses synthetic data and does not
          establish real-world effectiveness.
        """
    )

    st.warning(
        "CAUSAL-BANK is a research and supportive decision-support prototype. "
        "It must not be used to deny credit, change credit terms, penalize "
        "customers or make adverse financial decisions."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

footer_left, footer_right = st.columns([3, 1])

with footer_left:
    st.markdown(
        (
            '<div class="footer-line">'
            "◈ CAUSAL-BANK / CAUSAL RESEARCH & DECISION INTELLIGENCE"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

with footer_right:
    st.markdown(
        '<div class="footer-line">SYNTHETIC DATA ONLY</div>',
        unsafe_allow_html=True,
    )
