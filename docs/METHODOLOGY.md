# CAUSAL-BANK: Research Methodology

## 1. Overview

This document describes the experimental methodology used in CAUSAL-BANK to evaluate machine-learning-based uplift modelling for supportive repayment interventions in banking.

The study investigates whether an uplift model can identify customers who are more likely to benefit from an intervention, and whether using these predictions to allocate a limited intervention budget improves policy value.

The experimental framework combines:

- Synthetic banking data generation.
- Multiple causal-effect and treatment-assignment scenarios.
- Individual treatment effect estimation using a T-Learner.
- Validation-based model selection using doubly robust policy value.
- Out-of-sample policy evaluation.
- Paired comparisons against alternative intervention policies.
- Multi-seed uncertainty analysis.

All experiments use synthetic data. No real customer records or personally identifiable information are used.

## 2. Experimental Design

### 2.1 Synthetic banking environment

The experiments simulate a banking repayment environment in which customers may receive a supportive repayment intervention.

The generated dataset contains customer-level characteristics, a binary treatment indicator, a repayment outcome, and a synthetic individual treatment effect.

The customer characteristics used by the modelling pipeline include:

| Feature | Description |
|---|---|
| `monthly_income` | Customer's monthly income |
| `outstanding_balance` | Outstanding amount owed |
| `days_past_due` | Number of days a repayment is overdue |
| `prior_missed_payments` | Historical missed-payment information |
| `credit_utilization` | Credit utilization measure |

The treatment variable is:

- `treatment`: whether the customer received the simulated intervention.

The observed outcome is:

- `repaid_30d`: whether the customer repaid within the simulated 30-day outcome window.

The synthetic ground-truth effect is:

- `true_ite`: the known individual treatment effect supplied by the simulation.

The ground-truth treatment effect allows the study to evaluate individual treatment effect predictions in addition to policy performance.

### 2.2 Experimental scenarios

The experiment evaluates seven scenarios:

1. `baseline`
2. `weak_effect`
3. `strong_heterogeneity`
4. `constant_effect`
5. `heterogeneous_assignment`
6. `moderate_heterogeneity`
7. `high_heterogeneity_matched`

These scenarios are designed to examine model behaviour under different simulated treatment-effect and assignment conditions.

The `heterogeneous_assignment` scenario is particularly important because treatment assignment is not constant across customers. The evaluation therefore uses scenario-specific treatment propensities.

The scenarios should be interpreted as controlled simulation environments, not as direct representations of real banking populations.

### 2.3 Sample size and random seeds

Each generated dataset contains 10,000 customers.

The multi-seed experiment uses ten random seeds:

`11, 22, 33, 44, 55, 66, 77, 88, 99, 111`

With seven scenarios and ten seeds per scenario, the experiment produces:

- 7 scenarios.
- 10 independent seed configurations per scenario.
- 70 total scenario-seed evaluations.
- 10,000 customers per generated dataset.

This design makes it possible to examine whether observed results are consistent across repeated simulation runs rather than relying on a single random sample.

## 3. Potential Outcomes and Individual Treatment Effects

The causal framework is based on the potential-outcomes perspective.

For each customer \(i\), define:

- \(Y_i(1)\): the potential outcome if the customer receives the intervention.
- \(Y_i(0)\): the potential outcome if the customer does not receive the intervention.

The individual treatment effect is:

\[
\tau_i = Y_i(1)-Y_i(0)
\]

Only one potential outcome is observed for each customer in a conventional experiment.

The synthetic environment provides the ground-truth treatment effect through `true_ite`, allowing estimated effects to be compared with the known simulated effect.

The model estimates conditional potential outcomes:

\[
\hat{\mu}_1(X_i)
=
\widehat{\mathbb{E}}[Y_i\mid X_i,T_i=1]
\]

\[
\hat{\mu}_0(X_i)
=
\widehat{\mathbb{E}}[Y_i\mid X_i,T_i=0]
\]

The estimated individual treatment effect is:

\[
\hat{\tau}_i
=
\hat{\mu}_1(X_i)-\hat{\mu}_0(X_i)
\]

A positive estimated effect indicates that the model predicts a higher repayment probability under intervention than without intervention.

## 4. Uplift Modelling: T-Learner

### 4.1 Model selection

CAUSAL-BANK uses a T-Learner architecture for individual treatment effect estimation.

The T-Learner fits two separate outcome models:

1. A model trained on customers in the treatment group.
2. A model trained on customers in the control group.

The two models estimate the conditional outcome under treatment and control, respectively.

The estimated treatment effect is the difference between their predictions.

### 4.2 Base estimator

The experimental evaluation uses `RandomForestClassifier` as the base estimator.

The configured model uses:

- 200 trees.
- Random seed corresponding to the experimental run.
- Parallel processing through `n_jobs=-1`.
- A configurable `min_samples_leaf` parameter.

The candidate minimum leaf sizes are:

`20, 50, 100, 200`

The leaf-size parameter controls the minimum number of observations required in a leaf and therefore influences the complexity and smoothness of the fitted outcome models.

### 4.3 Why use a T-Learner?

The T-Learner provides a straightforward way to estimate heterogeneous treatment effects by modelling the two treatment conditions separately.

It is useful as an initial uplift-modelling benchmark because it:

- Separates treated and untreated outcome estimation.
- Produces customer-level treatment-effect predictions.
- Supports flexible nonlinear outcome relationships through random forests.
- Provides a practical foundation for comparing more advanced uplift estimators later.

The T-Learner is not guaranteed to estimate individual treatment effects accurately. Its performance depends on the quality of the two outcome models and the available sample sizes in each treatment group.

## 5. Training, Validation, and Test Design

Each scenario-seed dataset is divided into three subsets:

| Subset | Approximate proportion | Purpose |
|---|---:|---|
| Training | 70% | Fit candidate outcome models |
| Validation | 15% | Select model complexity |
| Test | 15% | Final out-of-sample evaluation |

The split is performed using the experimental random seed.

### 5.1 Training

Candidate T-Learners are fitted using the training subset.

Each candidate uses the same random-forest configuration apart from its minimum leaf size.

### 5.2 Validation-based model selection

The candidate leaf sizes are evaluated using validation-set doubly robust policy value.

For each candidate:

1. Fit the T-Learner on the training subset.
2. Estimate treated and untreated potential outcomes on the validation subset.
3. Calculate predicted uplift.
4. Construct a targeting policy using the predicted uplift.
5. Estimate the policy value using the validation observations and their treatment propensities.
6. Compare the candidate's validation policy value with the other candidates.

The candidate with the highest validation policy value is selected.

Importantly, synthetic `true_ite` values are not used to select the model or tune its leaf size.

This avoids selecting a model using information that would not be available in a real-world deployment.

### 5.3 Final model fitting

After selecting the leaf size, the training and validation subsets are combined.

The final T-Learner is fitted again using this combined development dataset.

The test subset remains untouched until final evaluation.

This separation reduces the risk of reporting performance on data that influenced model selection.

## 6. Targeting Policy

The primary model-based policy targets the 30% of customers with the highest predicted uplift.

Let \(\hat{\tau}_i\) represent the estimated treatment effect for customer \(i\).

The targeting policy is:

\[
\pi(X_i)=
\begin{cases}
1 & \text{if customer }i\text{ is among the top 30\%}\\
0 & \text{otherwise}
\end{cases}
\]

Here:

- \(\pi(X_i)=1\) means the policy recommends intervention.
- \(\pi(X_i)=0\) means the policy does not recommend intervention.

The policy is intended to represent a capacity-constrained allocation strategy.

The 30% targeting fraction is fixed for the experiment.

### 6.1 Comparison policies

The model-based policy is evaluated against three alternatives:

**Random targeting**

A randomly selected 30% of test customers receive the intervention. The random policy uses a reproducible seed derived from the experimental seed.

**Treat-none policy**

No customers receive the intervention.

\[
\pi(X_i)=0
\]

**Treat-all policy**

Every customer receives the intervention.

\[
\pi(X_i)=1
\]

All policies are evaluated on the same test observations.

The treat-all policy is a reference comparison rather than a capacity-matched alternative: it intervenes on 100% of customers, while the model and random policies intervene on 30%.

## 7. Doubly Robust Policy Evaluation

### 7.1 Motivation

A policy should not be evaluated only by comparing observed repayment rates among customers selected by different strategies.

Treatment assignment can affect which outcomes are observed, and the evaluation must account for the treatment-assignment mechanism.

CAUSAL-BANK therefore uses a doubly robust policy-value estimator.

The estimator combines:

- Estimated conditional outcomes.
- The observed treatment and repayment outcome.
- The treatment-assignment propensity.

### 7.2 Treatment propensity

Define the treatment propensity as:

\[
e(X_i)=P(T_i=1\mid X_i)
\]

For the randomized scenarios, the evaluation uses a treatment propensity of 0.5.

For the heterogeneous-assignment scenario, the evaluation calculates the scenario-specific propensity using the known simulated assignment mechanism.

Using the known propensity is appropriate for this controlled simulation because the assignment mechanism is defined by the data-generating process.

It should not be interpreted as evidence that treatment propensities would be known in an observational banking dataset.

### 7.3 Doubly robust policy-value estimator

Let:

- \(\pi(X_i)\) be the policy decision.
- \(\hat{\mu}_1(X_i)\) be the estimated outcome under treatment.
- \(\hat{\mu}_0(X_i)\) be the estimated outcome under control.
- \(T_i\) be the observed treatment.
- \(Y_i\) be the observed outcome.
- \(e(X_i)\) be the treatment propensity.

Define the policy-specific outcome prediction:

\[
\hat{\mu}_{\pi}(X_i)
=
\pi(X_i)\hat{\mu}_1(X_i)
+
(1-\pi(X_i))\hat{\mu}_0(X_i)
\]

The doubly robust contribution for customer \(i\) is:

\[
\begin{aligned}
\hat{\phi}_i(\pi)
=&\ \hat{\mu}_{\pi}(X_i)\\
&+
\frac{\mathbb{1}(T_i=\pi(X_i))}
{P(T_i=\pi(X_i)\mid X_i)}
\left[Y_i-\hat{\mu}_{T_i}(X_i)\right]
\end{aligned}
\]

The estimated policy value is:

\[
\hat{V}(\pi)
=
\frac{1}{n}\sum_{i=1}^{n}\hat{\phi}_i(\pi)
\]

The estimated policy value represents the expected outcome under the specified intervention policy, as estimated by the doubly robust procedure.

### 7.4 Interpretation

The estimator combines an outcome-model component with an inverse-propensity-weighted residual correction.

Under the usual identification conditions, the doubly robust approach can remain consistent if either the outcome model or the treatment propensity model is correctly specified.

In this synthetic experiment, the treatment propensity is supplied by the known simulation mechanism. This makes the evaluation more controlled than an observational setting in which propensity scores must themselves be estimated.

Doubly robust estimation does not eliminate all sources of bias or uncertainty. Its validity still depends on the causal identification assumptions and the quality of the nuisance estimates.

## 8. Policy Comparisons

The final test-set evaluation estimates the value of four policies:

1. Model-based 30% targeting.
2. Random 30% targeting.
3. Treat-none.
4. Treat-all.

The primary comparison is between model-based targeting and random targeting because both policies have the same intervention capacity.

The model-based policy is also compared with treat-none to evaluate whether targeted intervention improves estimated outcomes relative to no intervention.

The treat-all comparison provides an additional reference point, but it does not hold intervention capacity constant.

### 8.1 Paired policy differences

Policy comparisons use customer-level doubly robust contributions calculated on the same test observations.

For policies \(A\) and \(B\), define:

\[
\hat{d}_i
=
\hat{\phi}_i(A)-\hat{\phi}_i(B)
\]

The estimated paired policy-value difference is:

\[
\hat{\Delta}_{A,B}
=
\frac{1}{n}\sum_{i=1}^{n}\hat{d}_i
\]

The standard error is calculated from the sample standard deviation of the paired contributions:

\[
SE(\hat{\Delta}_{A,B})
=
\frac{s_d}{\sqrt{n}}
\]

where \(s_d\) is the sample standard deviation of the customer-level differences.

A positive estimated difference favours policy \(A\), while a negative difference favours policy \(B\).

Pairing the comparisons on the same test observations accounts for the shared evaluation sample and avoids treating the two policy estimates as independent.

## 9. Uncertainty Quantification

CAUSAL-BANK evaluates uncertainty at two levels.

### 9.1 Within-seed test-set confidence intervals

For each scenario-seed evaluation, the policy-value standard error is calculated from the individual doubly robust contributions.

The reported 95% normal-approximation confidence interval is:

\[
\hat{V}(\pi)\pm1.96SE(\hat{V}(\pi))
\]

For paired policy differences, the same normal-approximation structure is applied to the paired customer-level contributions:

\[
\hat{\Delta}_{A,B}
\pm
1.96SE(\hat{\Delta}_{A,B})
\]

These intervals describe uncertainty within an individual test-set evaluation, conditional on the fitted development models and the evaluation procedure.

### 9.2 Cross-seed confidence intervals

The experiment also examines variation across the ten independent seeds for each scenario.

For a given scenario, let:

- \(\bar{\Delta}\) be the mean paired policy difference across seeds.
- \(s_{\Delta}\) be its sample standard deviation.
- \(m=10\) be the number of seeds.

The cross-seed standard error is:

\[
SE_{\text{seed}}
=
\frac{s_{\Delta}}{\sqrt{m}}
\]

The 95% Student's t confidence interval is:

\[
\bar{\Delta}
\pm
t_{0.975,m-1}SE_{\text{seed}}
\]

With ten seeds, the degrees of freedom are nine.

These intervals summarize variation across repeated simulation runs. They are distinct from the within-seed confidence intervals calculated from individual test observations.

### 9.3 Interpretation of confidence intervals

For a paired policy difference:

- An interval entirely above zero indicates evidence favouring the first policy.
- An interval entirely below zero indicates evidence favouring the comparison policy.
- An interval containing zero does not establish a clear difference at the corresponding confidence level.

The interpretation should consider both the magnitude of the estimated difference and its uncertainty.

A confidence interval containing zero does not prove that two policies are equivalent.

## 10. Individual Treatment Effect Prediction Metrics

In addition to policy evaluation, the study assesses the accuracy of individual treatment effect predictions.

The model's estimated treatment effects are compared with the synthetic ground-truth `true_ite`.

The evaluation uses:

### 10.1 Mean Absolute Error

\[
MAE
=
\frac{1}{n}
\sum_{i=1}^{n}
|\hat{\tau}_i-\tau_i|
\]

MAE measures the average absolute difference between predicted and true individual treatment effects.

### 10.2 Root Mean Squared Error

\[
RMSE
=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
(\hat{\tau}_i-\tau_i)^2
}
\]

RMSE penalizes larger prediction errors more heavily than MAE.

### 10.3 Pearson correlation

Pearson correlation measures the linear association between predicted and true individual treatment effects.

Correlation is undefined when either vector has zero variance. In those cases, the result is recorded as missing rather than assigning an artificial value.

### 10.4 Constant-effect baseline

A constant-effect baseline predicts the same treatment effect for every test customer.

Its estimated effect is calculated from the development data. For randomized scenarios, the baseline uses the difference in observed group means. For the heterogeneous-assignment scenario, it uses the inverse-propensity-weighted average treatment effect.

The T-Learner is compared against this baseline using MAE and RMSE.

These prediction metrics and the policy-value metrics measure different objectives. A model can have imperfect individual treatment effect predictions while still producing useful rankings, or it can achieve reasonable prediction error without improving intervention allocation.

## 11. Reproducibility

The experimental pipeline is designed to support reproducible execution.

The implementation uses:

- Explicit random seeds.
- Fixed scenario definitions.
- A fixed sample size per generated dataset.
- A fixed training, validation, and test design.
- A defined set of candidate leaf sizes.
- A consistent random-forest configuration.
- Reproducible random-policy generation.
- CSV outputs containing detailed run-level and aggregated results.

The main experiment produces:

`research/scenario_multiseed_dr_selection_results.csv`

This file contains the detailed results for each scenario-seed evaluation.

The aggregated results are saved to:

`research/scenario_multiseed_dr_selection_summary.csv`

The detailed results should be retained alongside the aggregated results so that reported summary statistics can be traced back to individual experimental runs.

## 12. Methodological Assumptions and Limitations

The methodology has several important limitations.

### 12.1 Synthetic data

The experiments use simulated customer data and do not establish that the same results will hold in real banking environments.

Real repayment behaviour may involve additional variables, measurement errors, changing economic conditions, institutional policies, and complex selection mechanisms.

### 12.2 Known treatment propensities

The simulation provides the treatment propensity used by the policy evaluator.

In a real observational dataset, the propensity mechanism would generally need to be estimated or justified using the study design.

### 12.3 Outcome-model quality

The T-Learner depends on the quality of the treatment and control outcome models.

Errors in either model can affect individual treatment effect estimates and the resulting policy.

### 12.4 Identification assumptions

Causal interpretation requires assumptions such as:

- Consistency of observed outcomes with the corresponding potential outcomes.
- Conditional exchangeability, or an appropriate randomized assignment design.
- Positivity, meaning that relevant treatment conditions have nonzero probability for the evaluated customer profiles.
- Correct specification of the treatment-assignment mechanism when propensity-based identification relies on it.

These assumptions are easier to control in a synthetic environment than in real observational banking data.

### 12.5 Policy capacity

The primary model and random policies both target 30% of customers.

The treat-all policy targets 100%, so its results should not be interpreted as a capacity-matched comparison.

The current experiment does not yet incorporate intervention costs, operational capacity constraints beyond the targeting fraction, customer contact limits, or long-term customer outcomes.

### 12.6 Confidence intervals

The within-seed intervals use normal approximations based on estimated customer-level contributions.

The cross-seed intervals use a Student's t procedure across ten simulation seeds.

These quantify different sources of variation and should not be treated as interchangeable.

### 12.7 External validity

The study is a controlled methodological evaluation. It is not evidence that deploying an automated intervention policy would improve repayment outcomes in a real financial institution.

Any future real-world application would require appropriate experimentation, governance, privacy safeguards, fairness assessment, and operational validation.

## 13. Methodology Summary

The CAUSAL-BANK experimental pipeline follows this sequence:

1. Generate a synthetic banking dataset for a specified scenario and random seed.
2. Divide the dataset into training, validation, and test subsets.
3. Fit candidate T-Learners using the training subset.
4. Select the minimum leaf size using validation-set doubly robust policy value.
5. Refit the selected model using the combined training and validation data.
6. Predict potential outcomes and individual treatment effects on the untouched test subset.
7. Construct the model-based top-30% targeting policy.
8. Construct random, treat-none, and treat-all comparison policies.
9. Estimate policy values using doubly robust evaluation.
10. Calculate paired policy differences and within-seed confidence intervals.
11. Evaluate individual treatment effect prediction metrics against synthetic ground truth.
12. Repeat the experiment across seven scenarios and ten random seeds.
13. Aggregate the results and calculate cross-seed confidence intervals.

The resulting methodology provides a reproducible framework for investigating the relationship between uplift prediction accuracy and intervention policy performance under controlled synthetic banking conditions.