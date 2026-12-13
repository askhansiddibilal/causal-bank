# CAUSAL-BANK

### Causal Inference, Experimentation and Uplift Modeling for Banking

**CAUSAL-BANK** is an open-source research and software project focused on applying causal inference, controlled experimentation, and uplift modeling to supportive repayment interventions in banking and financial services.

The central research question is:

> Which customers improve their repayment outcomes because of a supportive intervention, rather than simply being customers who were already likely to repay?

The project aims to develop a reusable Python library, reproducible research experiments, and an interactive decision-support application.

## Project Objectives

- Generate reproducible synthetic banking datasets.
- Implement causal inference and treatment-effect estimation methods.
- Evaluate randomized experiments.
- Develop uplift modeling techniques.
- Estimate heterogeneous treatment effects.
- Evaluate intervention-targeting policies.
- Build an interactive decision-support application.
- Produce rigorous, reproducible academic research.

## Project Architecture

```text
causal-bank/
├── causalbank/
│   ├── causal/             # Causal inference methods
│   ├── data/               # Synthetic data generation
│   └── uplift/             # Uplift modeling
├── app/
│   └── streamlit_app.py    # Interactive dashboard
├── examples/               # Research and evaluation scripts
├── research/
│   ├── figures/            # Research figures
│   ├── RESULTS.md          # Experimental findings
│   └── CAUSAL_BANK_RESEARCH_PAPER.md
├── docs/
│   ├── METHODOLOGY.md
│   └── RESEARCH_PAPER_OUTLINE.md
├── tests/                  # Automated tests
├── pyproject.toml
├── README.md
└── LICENSE
```

## Installation

CAUSAL-BANK requires Python 3.11 or later.

Clone the repository:

```bash
git clone https://github.com/askhansiddibilal/causal-bank.git
cd causal-bank
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the package:

```bash
python -m pip install --upgrade pip
pip install -e .
```

Install the dashboard dependency:

```bash
pip install streamlit
```

For development and testing:

```bash
pip install pytest ruff
```

For research figures:

```bash
pip install -e ".[research]"
```

## Running the Dashboard

```bash
streamlit run app/streamlit_app.py
```

The application provides an interactive environment for exploring:

- Synthetic banking scenarios.
- Predicted treatment effects.
- Customer-level uplift estimates.
- Supportive intervention targeting.
- Doubly robust policy evaluation.
- Comparisons between targeting strategies.

All dashboard experiments use synthetic data.

## Running Tests

Run the complete test suite:

```bash
pytest -q
```

Run uplift-model tests:

```bash
pytest tests/test_uplift.py -q
```

Run code-quality checks:

```bash
ruff check .
```

## Research Methodology

The initial research framework uses synthetic banking data with known treatment effects.

The synthetic scenarios include:

- Baseline effects.
- Weak treatment effects.
- Strong treatment heterogeneity.
- Constant treatment effects.
- Heterogeneous treatment assignment.
- Moderate treatment heterogeneity.
- High treatment heterogeneity with matched average treatment effects.

### Uplift Modeling

The project implements a T-Learner to estimate potential outcomes under treatment and control.

\[
\hat{\tau}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)
\]

Where:

- \(\hat{\mu}_1(x)\) represents predicted outcomes under intervention.
- \(\hat{\mu}_0(x)\) represents predicted outcomes without intervention.

### Policy Evaluation

The project evaluates intervention-targeting strategies using doubly robust policy-value estimation.

The evaluation compares model-based targeting with random targeting, no intervention, and treating all eligible customers.

Model-based and random targeting are compared at equal intervention capacity.

### Research Integrity

- Synthetic ground-truth treatment effects (`true_ite`) are reserved for benchmarking.
- Ground-truth treatment effects must not be used as model inputs or for model selection.
- Policy selection must not use test-set ground truth.
- Evaluation results should distinguish treatment-effect prediction accuracy from policy value.
- Experimental findings must be reported with appropriate uncertainty and limitations.

See `docs/METHODOLOGY.md` and `research/RESULTS.md` for further details.

## Responsible Use

CAUSAL-BANK is designed for research and supportive repayment decision support.

Its intended applications include evaluating:

- Repayment reminders.
- Financial guidance.
- Customer assistance.
- Other supportive repayment interventions.

The project is **not intended for automatic lending, creditworthiness assessment, credit restriction, or adverse-action decisions**.

Initial development and experimentation use synthetic data rather than confidential customer information.

## Current Development Status

**Pre-Alpha — Active Research and Development**

Implemented components include:

- Synthetic banking data generation.
- Causal inference modules.
- T-Learner uplift modeling.
- Treatment-effect evaluation.
- Multi-scenario research experiments.
- Doubly robust policy evaluation.
- Streamlit decision-support dashboard.
- Automated test suite.
- Research manuscript and figures.

The project is undergoing continued methodological validation, software-quality improvements, and research development.

## Future Development

- Expand causal estimation methods.
- Improve uplift-model benchmarking.
- Strengthen statistical validation.
- Improve package documentation and installation.
- Expand reproducibility and robustness experiments.
- Prepare the research for academic review.
- Develop a stable open-source release.

## Author and Repository

**GitHub:** [@askhansiddibilal](https://github.com/askhansiddibilal)

**Repository:** [CAUSAL-BANK](https://github.com/askhansiddibilal/causal-bank)

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).