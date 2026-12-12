# CAUSAL-BANK: Research Paper Outline

## Working Title

**Evaluating Machine Learning-Based Uplift Modelling for Capacity-Constrained Supportive Repayment Interventions in Banking: A Synthetic Multi-Scenario Study**

## 1. Research Overview

### 1.1 Research Domain

Banking and financial services, with a focus on causal inference, heterogeneous treatment effects, uplift modelling, and intervention allocation.

### 1.2 Central Research Question

Can machine-learning-based uplift modelling improve the allocation of supportive repayment interventions under limited intervention capacity?

### 1.3 Research Motivation

Traditional predictive models estimate the probability of an outcome, such as repayment, but do not necessarily identify which customers benefit most from an intervention.

Uplift modelling attempts to estimate the incremental effect of an intervention on an individual or subgroup.

In a banking context, this distinction could help allocate supportive repayment interventions more effectively.

However, accurate individual treatment-effect prediction does not automatically guarantee improved policy value.

This research investigates that distinction through controlled synthetic experiments.

### 1.4 Research Scope

The initial study uses synthetic banking data exclusively.

It does not use real customer records, make real lending decisions, or claim demonstrated effectiveness in a live banking environment.

---

## 2. Research Objectives

The study has the following objectives:

1. Develop a reproducible synthetic banking data-generation framework.
2. Construct multiple causal scenarios with different treatment-effect structures.
3. Implement causal inference and treatment-effect estimation methods.
4. Develop a machine-learning-based T-Learner uplift model.
5. Evaluate intervention policies under a fixed 30% targeting capacity.
6. Compare model targeting against random targeting and non-targeted policies.
7. Quantify uncertainty using paired doubly robust estimates and multi-seed confidence intervals.
8. Investigate the relationship between treatment-effect prediction accuracy and policy performance.
9. Establish a reusable experimental foundation for future uplift-modelling research.

---

## 3. Research Questions

### RQ1 — Treatment-effect estimation

How accurately can a machine-learning T-Learner estimate heterogeneous treatment effects across different synthetic banking scenarios?

### RQ2 — Targeting effectiveness

Does model-based targeting produce greater policy value than random targeting when both policies intervene with the same proportion of customers?

### RQ3 — Intervention effectiveness

Does a capacity-constrained model-targeting policy produce greater estimated policy value than a policy that provides no intervention?

### RQ4 — Scenario sensitivity

How does the performance of uplift modelling change under weak effects, constant effects, strong heterogeneity, and heterogeneous treatment assignment?

### RQ5 — Predictive accuracy versus policy value

Does improved individual treatment-effect prediction translate into better intervention-policy performance?

---

## 4. Research Hypotheses

The following hypotheses will guide the analysis.

**H1:** The T-Learner's treatment-effect prediction performance varies across synthetic data-generating scenarios.

**H2:** Model-based targeting produces greater policy value than random targeting under an equal intervention-capacity constraint.

**H3:** The top-30% model-targeting policy produces greater policy value than the no-intervention policy in scenarios with beneficial treatment effects.

**H4:** The relationship between treatment-effect prediction accuracy and policy-value improvement is not necessarily consistent across scenarios.

These are research hypotheses, not established findings. They must be evaluated against the experimental evidence.

---

## 5. Synthetic Data and Experimental Design

### 5.1 Data Generation

The study uses synthetic banking customer observations.

The existing feature set includes:

- Monthly income
- Outstanding balance
- Days past due
- Prior missed payments
- Credit utilization

Treatment represents assignment to a supportive repayment intervention.

The binary outcome represents repayment within 30 days.

The synthetic framework also provides true individual treatment effects for evaluation.

### 5.2 Experimental Scenarios

Seven scenarios are included:

1. Baseline
2. Weak effect
3. Strong heterogeneity
4. Constant effect
5. Heterogeneous assignment
6. Moderate heterogeneity
7. High heterogeneity matched

Each scenario represents a different experimental condition.

### 5.3 Multi-Seed Evaluation

Each scenario is evaluated using ten random seeds:

`11, 22, 33, 44, 55, 66, 77, 88, 99, 111`

This produces 70 scenario-seed experiments.

Each experiment contains 10,000 synthetic customer observations.

### 5.4 Data Splitting

The experimental workflow uses:

- 70% training data
- 15% validation data
- 15% test data

Hyperparameter selection uses validation data.

Final policy evaluation uses the independent test set.

True individual treatment effects are not used for model training or hyperparameter selection.

---

## 6. Methodology

### 6.1 Causal Inference

The project implements causal effect estimation and inference using synthetic observational and randomized treatment-assignment settings.

DoWhy is used for causal model construction and refutation analysis.

### 6.2 Uplift Modelling

A Random Forest T-Learner estimates:

- Expected outcome under treatment.
- Expected outcome under control.
- Individual treatment-effect predictions.

The estimated uplift is:

`ITE(x) = mu_1(x) - mu_0(x)`

### 6.3 Baseline Model

A constant-effect baseline is used as a reference for individual treatment-effect prediction.

This provides a comparison between a simple treatment-effect estimate and a heterogeneous machine-learning model.

### 6.4 Hyperparameter Selection

The T-Learner is evaluated using candidate minimum leaf sizes:

`20, 50, 100, 200`

The selected configuration is determined using validation-set doubly robust policy value.

### 6.5 Policy Construction

Four policies are compared:

1. Model targeting: top 30% of customers ranked by predicted uplift.
2. Random targeting: randomly selected 30%.
3. Treat none: no customers receive the intervention.
4. Treat all: all customers receive the intervention.

### 6.6 Doubly Robust Policy Evaluation

Policy values are estimated using a doubly robust estimator combining outcome-model predictions and inverse-propensity-weighted residual corrections.

Known treatment-assignment propensities from the synthetic data-generating process are used.

### 6.7 Paired Policy Comparisons

Customer-level doubly robust contributions are used to estimate paired differences between policies.

The comparisons include:

- Model targeting versus random targeting.
- Model targeting versus no intervention.
- Model targeting versus treating everybody.

### 6.8 Uncertainty Quantification

The project evaluates uncertainty using:

- Within-test-set paired standard errors and confidence intervals.
- Across-seed means and standard deviations.
- 95% Student-t confidence intervals across ten independent seeds.

The two types of confidence intervals represent different sources of variation and are reported separately.

---

## 7. Evaluation Metrics

### 7.1 Treatment-Effect Prediction Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Pearson correlation, where mathematically defined

### 7.2 Policy Evaluation Metrics

- Doubly robust policy value
- Paired policy-value difference
- Paired standard error
- 95% confidence interval
- Cross-seed mean policy-value difference
- Cross-seed Student-t confidence interval

### 7.3 Policy Comparison

The primary comparison is model targeting versus random targeting under the same 30% intervention capacity.

Treat-none and treat-all policies provide additional reference points.

---

## 8. Experimental Results

The initial experiment contains 70 scenario-seed evaluations.

The principal findings are:

1. The model-targeting policy does not demonstrate statistically significant superiority over random targeting in any of the seven scenarios using the cross-seed confidence intervals.
2. The model-targeting policy produces a positive estimated gain over the no-intervention policy in all seven scenarios.
3. The treat-all policy has a higher estimated policy value than the 30% model-targeting policy in every scenario.
4. The T-Learner achieves lower MAE and RMSE than the constant-effect baseline in 8 of 70 experiments for each metric.
5. The strong-heterogeneity scenario exhibits the largest mean estimated gain over the no-intervention policy.

The detailed numerical findings are documented in:

`research/RESULTS.md`

The detailed and aggregated experiment outputs are stored in the `research/` directory.

---

## 9. Discussion

The central finding is the distinction between intervention effectiveness and targeting effectiveness.

The model-targeting policy has positive estimated gains relative to no intervention, but does not demonstrate a statistically significant advantage over random targeting.

This suggests that the current model can identify a policy with positive estimated value without establishing that its ranking of individual treatment effects improves allocation efficiency.

The difference between predictive accuracy and policy performance is particularly important.

A model may estimate individual treatment effects imperfectly while still producing a useful policy. Conversely, a model that improves prediction metrics may not necessarily improve the resulting policy.

The treat-all comparison also illustrates why intervention capacity and cost must be considered when interpreting policy value.

These findings motivate further investigation of alternative uplift learners and cost-aware decision policies.

---

## 10. Limitations

The study has several limitations:

1. All data are synthetic.
2. Only seven designed data-generating scenarios are evaluated.
3. Ten seeds per scenario provide a limited representation of possible experimental variation.
4. The T-Learner may not capture all forms of treatment-effect heterogeneity.
5. The current policy evaluation does not incorporate intervention costs.
6. The treat-all comparison uses greater intervention capacity than the model-targeting policy.
7. The current findings do not establish real-world banking effectiveness.
8. Cross-seed confidence intervals quantify variation across the tested seeds and should not be interpreted as guarantees of generalization to real banking populations.

---

## 11. Planned Extensions

Potential future research directions include:

- Comparing T-Learner, S-Learner, and X-Learner approaches.
- Evaluating causal forests and additional heterogeneous treatment-effect estimators.
- Investigating calibration and ranking quality.
- Introducing intervention costs and budget constraints.
- Comparing policies across multiple targeting-capacity levels.
- Evaluating sensitivity to treatment-assignment mechanisms.
- Extending uncertainty analysis.
- Investigating fairness and subgroup policy performance.
- Developing an interactive decision-support application.

These extensions will be evaluated before making claims about practical deployment.

---

## 12. Research Contributions

The intended contributions of CAUSAL-BANK are:

1. A reproducible synthetic banking environment for causal and uplift-modelling experiments.
2. A multi-scenario evaluation framework for heterogeneous treatment-effect estimation.
3. A doubly robust policy-evaluation workflow with paired comparisons.
4. An empirical investigation of the distinction between treatment-effect prediction accuracy and policy performance.
5. An open-source Python library and an interactive research-oriented decision-support application.

The contributions should be assessed against the final implementation and experimental evidence rather than assumed in advance.

---

## 13. Planned Figures and Tables

The research paper should eventually include:

1. CAUSAL-BANK system architecture.
2. Synthetic causal data-generating process diagram.
3. Treatment-effect distributions across scenarios.
4. T-Learner versus constant-effect baseline prediction performance.
5. Model-versus-random policy-value comparison with confidence intervals.
6. Model-versus-no-intervention comparison.
7. Model-versus-treat-all comparison.
8. Cross-seed policy-value stability.
9. Summary table of all seven experimental scenarios.

---

## 14. Reproducibility

Primary implementation:

`examples/evaluate_scenario_multiseed.py`

Detailed results:

`research/scenario_multiseed_dr_selection_results.csv`

Aggregated results:

`research/scenario_multiseed_dr_selection_summary.csv`

Experimental interpretation:

`research/RESULTS.md`

The project uses synthetic data and records experiment seeds for reproducibility.

The current test suite reports 64 passing tests, and the project-wide Ruff check passes.

---

## 15. Current Research Status

**Current stage:** Initial multi-scenario experimental evaluation completed.

**Completed:** Synthetic data generation, causal modelling, T-Learner implementation, multi-seed evaluation, doubly robust policy evaluation, paired policy comparisons, uncertainty analysis, and initial research-results documentation.

**Remaining:** Publication-quality figures, expanded methodology documentation, additional model comparisons, robustness extensions, manuscript development, and application integration.

This outline is a working research plan. Claims and conclusions should be updated as additional experiments are completed.
