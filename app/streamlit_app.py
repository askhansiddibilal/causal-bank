"""CAUSAL-BANK interactive decision-support dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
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

st.set_page_config(
    page_title="CAUSAL-BANK | Decision Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# INSTITUTIONAL DARK DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --bg-main: #090d12;
        --bg-sidebar: #0d131b;
        --bg-card: #111a24;
        --border: #233140;
        --border-soft: #1b2936;
        --text-primary: #edf2f7;
        --text-secondary: #94a3b2;
        --text-muted: #647587;
        --accent: #39b98a;
        --positive: #48c99a;
    }

    .stApp {
        background: var(--bg-main);
        color: var(--text-primary);
    }

    [data-testid="stHeader"] {
        background: #090d12;
    }

    .main .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--bg-sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text-primary);
    }

    [data-testid="stSidebar"] label {
        color: var(--text-secondary) !important;
    }

    /* Typography */
    h1, h2, h3, h4 {
        color: var(--text-primary) !important;
        letter-spacing: -0.5px;
    }

    p, li {
        color: var(--text-secondary);
    }

    [data-testid="stCaptionContainer"] {
        color: var(--text-muted);
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 20px 21px;
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-size: 0.78rem;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-size: 1.75rem;
        font-weight: 650;
    }

    /* Executive header */
    .hero {
        padding: 28px 30px;
        background: #101923;
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 8px;
        margin-bottom: 25px;
    }

    .hero-label {
        color: var(--accent);
        font-size: 0.72rem;
        letter-spacing: 2.5px;
        font-weight: 750;
        margin-bottom: 13px;
    }

    .hero h1 {
        color: var(--text-primary);
        font-size: 2rem;
        margin-bottom: 9px;
    }

    .hero-subtitle {
        color: var(--text-secondary);
        font-size: 0.92rem;
        line-height: 1.6;
    }

    /* Layout */
    [data-testid="stHorizontalBlock"] {
        gap: 1rem;
    }

    hr {
        border-color: var(--border-soft) !important;
        margin-top: 1.8rem;
        margin-bottom: 1.8rem;
    }

    /* Research notice */
    .notice {
        background: #101d1c;
        border: 1px solid #24483e;
        border-left: 3px solid var(--accent);
        padding: 15px 18px;
        border-radius: 6px;
        color: #c5d8d0;
        font-size: 0.83rem;
        line-height: 1.6;
    }

    .notice strong {
        color: var(--positive);
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
    }

    /* Buttons */
    .stButton > button {
        background: #173b31;
        color: #d8f5e9;
        border: 1px solid #285a49;
        border-radius: 6px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background: #205442;
        border-color: var(--accent);
        color: white;
    }

    /* Selectors */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: #111a24;
        border-color: var(--border);
    }

    /* Charts */
    [data-testid="stVegaLiteChart"],
    [data-testid="stArrowVegaLiteChart"] {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 10px;
    }

    .stMainBlockContainer {
        padding-bottom: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA GENERATION AND MODEL TRAINING
# ============================================================


@st.cache_data(show_spinner=False)
def load_data(n_customers, seed, scenario):
    return generate_synthetic_bank_data(
        n_customers=n_customers,
        random_state=seed,
        scenario=scenario,
    )


@st.cache_resource(show_spinner="Training the T-Learner...")
def train_model(n_customers, seed, scenario):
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
    results["predicted_uplift"] = predictions["mu_1"] - predictions["mu_0"]

    # Ground truth is used only for synthetic holdout evaluation.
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
# SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.markdown("## ◈ CAUSAL-BANK")
st.sidebar.caption("RESEARCH & DECISION INTELLIGENCE")
st.sidebar.divider()

st.sidebar.markdown("### Experiment configuration")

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
st.sidebar.caption("CAUSAL-BANK v0.1.0")
st.sidebar.caption("Synthetic data only")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">CAUSAL-BANK / DECISION INTELLIGENCE</div>
        <h1>Supportive Repayment Analytics</h1>
        <div class="hero-subtitle">
            Causal inference, treatment-effect estimation and
            capacity-constrained intervention targeting.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="notice">
        <strong>Research environment:</strong>
        This application uses entirely synthetic banking data.
        Predictions are experimental estimates, not recommendations
        for real customer decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

with st.spinner("Preparing synthetic experiment and fitting model..."):
    results, uplift_mae, uplift_rmse, train_size = train_model(
        int(n_customers),
        int(seed),
        scenario,
    )

test_size = len(results)


# ============================================================
# TARGETING POLICY
# ============================================================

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

potential_outcomes = results[["predicted_control", "predicted_intervention"]].rename(
    columns={
        "predicted_control": "mu_0",
        "predicted_intervention": "mu_1",
    }
)

test_propensity = calculate_propensity(results, scenario)

model_policy = np.zeros(test_size, dtype=int)
model_policy[np.argsort(results["predicted_uplift"].to_numpy())[-target_count:]] = 1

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
# EXPERIMENT OVERVIEW
# ============================================================

st.markdown("### Experiment overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Synthetic customers", f"{int(n_customers):,}")

with col2:
    st.metric("Training observations", f"{train_size:,}")

with col3:
    st.metric("Held-out observations", f"{test_size:,}")

with col4:
    st.metric("Targeting capacity", f"{targeting_fraction}%")

st.write("")

st.markdown("### Uplift model performance")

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
    "ITE accuracy is evaluated against synthetic ground truth "
    "on held-out customers only. It is not evidence of real-world "
    "predictive performance."
)

st.divider()


# ============================================================
# TREATMENT-EFFECT ANALYSIS
# ============================================================

st.markdown("### Treatment-effect analysis")

left, right = st.columns(2)

with left:
    st.markdown("#### Predicted uplift distribution")

    histogram, bin_edges = np.histogram(
        results["predicted_uplift"],
        bins=25,
    )

    histogram_data = pd.DataFrame(
        {"Customers": histogram},
        index=[
            f"{bin_edges[i]:.3f} to {bin_edges[i + 1]:.3f}"
            for i in range(len(histogram))
        ],
    )

    st.bar_chart(histogram_data)

with right:
    st.markdown("#### Potential repayment probabilities")

    probability_data = pd.DataFrame(
        {
            "No intervention": results["predicted_control"].mean(),
            "Supportive intervention": (results["predicted_intervention"].mean()),
        },
        index=["Average predicted probability"],
    )

    st.bar_chart(probability_data.T)

st.divider()


# ============================================================
# INTERVENTION TARGETING
# ============================================================

st.markdown("### Intervention targeting")

target1, target2, target3 = st.columns(3)

with target1:
    st.metric("Customers selected", f"{target_count:,}")

with target2:
    st.metric(
        "Average predicted uplift",
        f"{targeted['predicted_uplift'].mean():.4f}",
    )

with target3:
    st.metric(
        "Average predicted uplift — all customers",
        f"{results['predicted_uplift'].mean():.4f}",
    )

st.markdown("#### Highest-ranked synthetic customers")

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

st.divider()


# ============================================================
# DOUBLY ROBUST POLICY EVALUATION DISPLAY
# ============================================================

st.markdown("### Doubly robust policy evaluation")

st.caption(
    "Policy values are estimated on held-out synthetic observations. "
    "Confidence intervals quantify customer-level estimation uncertainty."
)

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

st.dataframe(
    pd.DataFrame(policy_rows),
    use_container_width=True,
    hide_index=True,
)

st.markdown("#### Paired policy comparisons")

st.caption(
    "Positive differences favour model targeting. "
    "The model and random policies use the same intervention capacity."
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

st.dataframe(
    pd.DataFrame(comparison_rows),
    use_container_width=True,
    hide_index=True,
)

random_comparison = paired_comparisons["Random targeting"]

if random_comparison["ci_lower"] > 0:
    st.success(
        "The model policy has a positive estimated value difference "
        "over random targeting, with a 95% confidence interval above zero."
    )
elif random_comparison["ci_upper"] < 0:
    st.warning(
        "The model policy has a lower estimated value than random targeting "
        "in this evaluation; the 95% confidence interval is below zero."
    )
else:
    st.info(
        "The 95% confidence interval for model versus random targeting "
        "includes zero. There is no conclusive evidence that model targeting "
        "outperforms random targeting at this intervention capacity."
    )

st.caption(
    "Treat-none and treat-all are reference benchmarks at 0% and 100% "
    "intervention capacity. They are not equal-capacity comparisons."
)


# ============================================================
# CUSTOMER-LEVEL EXPLORATION
# ============================================================

st.markdown("### Customer-level exploration")

selected_customer = st.selectbox(
    "Select a synthetic customer",
    ranked["customer_id"].tolist(),
)

customer = ranked.loc[ranked["customer_id"] == selected_customer].iloc[0]

customer1, customer2, customer3 = st.columns(3)

with customer1:
    st.metric(
        "Predicted repayment without intervention",
        f"{customer['predicted_control']:.1%}",
    )

with customer2:
    st.metric(
        "Predicted repayment with intervention",
        f"{customer['predicted_intervention']:.1%}",
    )

with customer3:
    st.metric(
        "Estimated treatment uplift",
        f"{customer['predicted_uplift']:+.2%}",
    )

details1, details2, details3 = st.columns(3)

with details1:
    st.write(f"**Monthly income:** ₹{customer['monthly_income']:,.2f}")
    st.write(f"**Outstanding balance:** ₹{customer['outstanding_balance']:,.2f}")

with details2:
    st.write(f"**Days past due:** {customer['days_past_due']}")
    st.write(f"**Previous missed payments:** {customer['prior_missed_payments']}")

with details3:
    st.write(f"**Credit utilization:** {customer['credit_utilization']:.1%}")
    st.write(
        f"**Selected by targeting policy:** {'Yes' if customer['targeted'] else 'No'}"
    )

st.divider()


# ============================================================
# METHODOLOGICAL NOTES
# ============================================================

st.markdown("### Methodological notes")

st.markdown(
    """
    - **Estimator:** Random Forest T-Learner with separate control
      and intervention outcome models.
    - **Evaluation:** 75% training and 25% held-out test data.
    - **Targeting:** Customers are ranked by predicted treatment uplift.
    - **Ground truth:** Synthetic `true_ite` is used only to calculate
      held-out evaluation metrics.
    - **Interpretation:** Predicted uplift is a model estimate of the
      difference in repayment probability, not a guaranteed outcome.
    - **Scope:** No real customer data, intervention costs, or
      operational decisions are involved.
    """
)

st.caption("CAUSAL-BANK | Experimental research software | Synthetic data only")
