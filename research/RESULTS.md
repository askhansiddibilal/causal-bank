# CAUSAL-BANK: Multi-Scenario Uplift and Policy Evaluation Results

**Status:** Initial experimental results  
**Dataset:** Synthetic banking and repayment-intervention data  
**Evaluation:** 7 scenarios × 10 random seeds = 70 experiments

---

## 1. Research objective

This experiment evaluates whether a machine-learning-based uplift model can identify customers who are more likely to benefit from a supportive repayment intervention.

The primary comparison is between:

- **Model targeting:** Treat the 30% of customers with the highest predicted individual treatment effects.
- **Random targeting:** Randomly select 30% of customers.
- **Treat none:** Do not intervene with any customers.
- **Treat all:** Intervene with every customer.

The main objective is to evaluate the quality of model-based intervention targeting, rather than simply measuring predictive accuracy.

All data used in these experiments are synthetic. No real banking customer data are used.

## 2. Experimental design

The evaluation covers seven synthetic scenarios:

1. Baseline
2. Weak effect
3. Strong heterogeneity
4. Constant effect
5. Heterogeneous assignment
6. Moderate heterogeneity
7. High heterogeneity matched

Each scenario is evaluated using ten random seeds:

`11, 22, 33, 44, 55, 66, 77, 88, 99, 111`

This produces 70 scenario-seed experiments.

Each experiment uses 10,000 synthetic customer observations.

The dataset is divided into:

- Training: 70%
- Validation: 15%
- Test: 15%

The validation set is used for selecting the T-Learner's minimum leaf size. Final policy evaluation is performed on the independent test set.

The true individual treatment effects are not used to train the model or select its hyperparameters.

## 3. Uplift modelling

A Random Forest T-Learner estimates the conditional outcome under treatment and control.

The individual treatment effect is estimated as:

`uplift(x) = mu_1(x) - mu_0(x)`

where:

- `mu_1(x)` represents the estimated outcome under treatment.
- `mu_0(x)` represents the estimated outcome under control.

The model uses candidate minimum leaf sizes of:

`20, 50, 100, 200`

The selected model is used to rank customers by predicted uplift.

The targeting policy selects the highest-ranking 30% of customers.

A constant-effect baseline is also evaluated for individual treatment-effect prediction.

## 4. Policy evaluation methodology

Policy values are estimated using a doubly robust estimator.

For an individual assigned treatment, the contribution to the estimated treated outcome is:

`mu_1(X) + T / e(X) * (Y - mu_1(X))`

For an individual assigned control, the contribution to the estimated control outcome is:

`mu_0(X) + (1 - T) / (1 - e(X)) * (Y - mu_0(X))`

The policy value combines these contributions according to the treatment decision made by the policy.

The propensity scores are known from the synthetic data-generating process.

Paired policy comparisons use customer-level differences between the doubly robust contributions of two policies.

Cross-seed confidence intervals are calculated using Student's t distribution with 9 degrees of freedom and a 95% confidence level.

The cross-seed intervals describe variation across the ten independent random-seed experiments. They are distinct from the within-test-set paired confidence intervals.

## 5. Model targeting versus random targeting

The following table reports the mean paired policy-value difference across ten seeds and its 95% cross-seed confidence interval.

A positive difference favours model targeting.

| Scenario | Mean gain | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | -0.00018 | -0.00779 | 0.00742 |
| Constant effect | -0.00276 | -0.01127 | 0.00575 |
| Heterogeneous assignment | 0.00389 | -0.00214 | 0.00992 |
| High heterogeneity matched | 0.00112 | -0.01318 | 0.01543 |
| Moderate heterogeneity | -0.00890 | -0.01889 | 0.00109 |
| Strong heterogeneity | 0.00344 | -0.00273 | 0.00962 |
| Weak effect | -0.00391 | -0.01265 | 0.00483 |

### Interpretation

All seven confidence intervals include zero.

Consequently, the experiments do not establish a statistically significant improvement in policy value from model targeting over random targeting.

The model-targeting policy had a higher estimated value than random targeting in 33 of the 70 individual experiments.

These findings indicate that the current T-Learner does not demonstrate reliable superiority over random targeting under the tested experimental conditions.

### Figure 1 — Model targeting versus random targeting

The forest plot displays the mean paired policy-value differences and their 95% cross-seed confidence intervals across all seven scenarios.

![Figure 1: Model targeting versus random targeting](figures/figure_1_model_vs_random.png)

[View or download Figure 1 (PDF)](figures/figure_1_model_vs_random.pdf)

## 6. Model targeting versus treating nobody

A positive gain indicates that model targeting produces a higher estimated policy value than making no interventions.

| Scenario | Mean gain | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | 0.03110 | 0.02526 | 0.03694 |
| Constant effect | 0.01559 | 0.01104 | 0.02014 |
| Heterogeneous assignment | 0.03142 | 0.02509 | 0.03774 |
| High heterogeneity matched | 0.03088 | 0.01875 | 0.04301 |
| Moderate heterogeneity | 0.02244 | 0.01384 | 0.03104 |
| Strong heterogeneity | 0.06088 | 0.05404 | 0.06773 |
| Weak effect | 0.00727 | 0.00205 | 0.01249 |

### Interpretation

All seven cross-seed confidence intervals are above zero.

The top-30% model-targeting policy therefore has a positive estimated policy-value gain relative to the no-intervention policy in every tested scenario.

The largest mean gain occurs in the strong-heterogeneity scenario.

These results support the usefulness of evaluating intervention policies against a no-intervention baseline. They do not, by themselves, establish that machine-learning targeting is better than random targeting.

### Figure 2 — Model targeting versus no intervention

The forest plot shows the estimated policy-value advantage of model targeting over the no-intervention policy.

![Figure 2: Model targeting versus no intervention](figures/figure_2_model_vs_no_intervention.png)

[View or download Figure 2 (PDF)](figures/figure_2_model_vs_no_intervention.pdf)

## 7. Model targeting versus treating everybody

A negative difference means the top-30% model policy has a lower estimated policy value than the treat-all policy.

| Scenario | Mean gain | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | -0.05775 | -0.07116 | -0.04435 |
| Constant effect | -0.04153 | -0.05218 | -0.03089 |
| Heterogeneous assignment | -0.05452 | -0.06497 | -0.04406 |
| High heterogeneity matched | -0.05515 | -0.07041 | -0.03989 |
| Moderate heterogeneity | -0.06493 | -0.07842 | -0.05144 |
| Strong heterogeneity | -0.11731 | -0.12140 | -0.11322 |
| Weak effect | -0.01808 | -0.02970 | -0.00646 |

### Interpretation

All seven confidence intervals are below zero.

The treat-all policy has a higher estimated policy value in every scenario.

However, these policies do not operate under the same intervention capacity:

- Model targeting treats 30% of customers.
- Treat-all treats 100% of customers.

Therefore, this comparison is a useful reference but not an equal-capacity targeting comparison.

A future study should incorporate intervention costs, capacity constraints, and customer-level consequences before interpreting this result as an operational recommendation.

### Figure 3 — Model targeting versus treat-all

The forest plot displays the policy-value difference between the top-30% model-targeting policy and the treat-all policy.

**Important:** The comparison uses different intervention capacities: 30% for model targeting and 100% for treat-all.

![Figure 3: Model targeting versus treat-all](figures/figure_3_model_vs_treat_all.png)

[View or download Figure 3 (PDF)](figures/figure_3_model_vs_treat_all.pdf)

## 8. Individual treatment-effect prediction

The T-Learner is also compared with a constant-effect baseline using individual treatment-effect prediction metrics.

Across the 70 experiments:

- Model MAE wins: 8
- Model RMSE wins: 8

The model therefore achieves lower prediction error than the constant-effect baseline in only 8 of the 70 experiments for each metric.

### Correlation limitations

Some Pearson correlation values are undefined.

The detailed results contain:

- 10 undefined model correlations.
- 25 undefined baseline correlations.

The implementation returns `NaN` when either the predicted or actual treatment effects have zero standard deviation.

This is mathematically appropriate because Pearson correlation is undefined when either variable is constant.

These values are retained as missing rather than replaced with zero.

MAE and RMSE remain interpretable in these cases.

## 9. Main findings

The experiments produce several important findings:

1. The current T-Learner does not demonstrate statistically significant superiority over random targeting in any of the seven scenarios.
2. Model targeting has a positive estimated policy-value gain over no intervention in all seven scenarios.
3. Treat-all has a higher estimated policy value than the 30% targeting policy, but it requires substantially greater intervention capacity.
4. Individual treatment-effect prediction performance is inconsistent relative to the constant-effect baseline.
5. The strong-heterogeneity scenario shows the largest estimated gain over no intervention.
6. Results vary across random seeds, making multi-seed evaluation important.
7. Predictive accuracy and policy-value improvement should be treated as distinct evaluation objectives.

## 10. Limitations

The following limitations apply to this experimental study:

- All observations are synthetic.
- The results depend on the specified synthetic data-generating processes.
- The evaluation covers seven designed scenarios rather than real-world banking populations.
- The study uses ten random seeds per scenario.
- The T-Learner may not capture all forms of treatment-effect heterogeneity.
- The evaluation does not incorporate financial intervention costs.
- The evaluation does not model operational capacity beyond the selected 30% targeting fraction.
- The treat-all policy is not capacity-matched with the model-targeting policy.
- The confidence intervals quantify variation across the tested seeds, not uncertainty across all possible real-world populations.
- The current results do not establish that the model will improve repayment outcomes in a real banking deployment.

## 11. Reproducibility and output files

The detailed experiment results are stored in:

`research/scenario_multiseed_dr_selection_results.csv`

The aggregated scenario summary is stored in:

`research/scenario_multiseed_dr_selection_summary.csv`

The earlier results generated before paired comparisons are preserved separately:

- `research/scenario_multiseed_dr_selection_results_pre_paired.csv`
- `research/scenario_multiseed_dr_selection_summary_pre_paired.csv`

The evaluation implementation is:

`examples/evaluate_scenario_multiseed.py`

The publication figure-generation implementation is:

`examples/create_publication_figures.py`

The generated publication figures are:

| Figure | PNG | PDF |
|---|---|---|
| Model versus random | `figure_1_model_vs_random.png` | `figure_1_model_vs_random.pdf` |
| Model versus no intervention | `figure_2_model_vs_no_intervention.png` | `figure_2_model_vs_no_intervention.pdf` |
| Model versus treat-all | `figure_3_model_vs_treat_all.png` | `figure_3_model_vs_treat_all.pdf` |

All six figure files are stored in `research/figures/`.

To regenerate all six figures from the aggregated results, run:

```bash
python examples/create_publication_figures.py
```

The project test suite currently reports:

`64 passed`

The project-wide Ruff lint and formatting checks also pass.

## 12. Conclusion

The current experiments demonstrate that doubly robust policy evaluation and multi-seed uncertainty analysis can be integrated into a synthetic banking uplift-modelling research workflow.

The most important result is that the current T-Learner policy has not established superiority over random targeting, despite producing positive estimated gains relative to no intervention.

This distinction is central to the research: a model can identify a policy that performs better than doing nothing without demonstrating that its targeting decisions are better than a random allocation of the same intervention capacity.

Further work should investigate alternative uplift learners, stronger heterogeneity-sensitive modelling approaches, cost-aware policy evaluation, and additional experimental scenarios.

The current results should be treated as an initial reproducible synthetic benchmark, not evidence of real-world banking effectiveness.