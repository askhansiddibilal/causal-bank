# Evaluating Machine Learning-Based Uplift Modelling for Capacity-Constrained Supportive Repayment Interventions in Banking: A Synthetic Multi-Scenario Study

**CAUSAL-BANK Research Manuscript — Version 0.1**

## Abstract

Banks and financial institutions may use predictive models to identify customers at risk of repayment difficulties. However, predicting repayment probability does not necessarily identify which customers benefit most from a supportive intervention. Uplift modelling addresses this distinction by estimating the incremental effect of treatment on an outcome.

This study investigates whether a machine-learning-based uplift model can improve the allocation of supportive repayment interventions under a fixed intervention-capacity constraint. We develop a reproducible synthetic banking environment and evaluate a Random Forest T-Learner across seven treatment-effect scenarios. Each scenario is evaluated using ten random seeds, with 10,000 synthetic observations per experiment, producing 70 experiments.

The T-Learner estimates conditional repayment outcomes under treatment and control. Candidate model configurations are selected using validation-set doubly robust policy value. The final model ranks customers by estimated individual treatment effect, and the highest-ranking 30% are selected for intervention. Model targeting is compared with random targeting at the same capacity, as well as treat-none and treat-all policies. Policy values are evaluated using a doubly robust estimator with treatment propensities supplied by the synthetic data-generating process. Paired policy comparisons and cross-seed confidence intervals quantify uncertainty.

Across the seven scenarios, model targeting does not demonstrate statistically significant superiority over random targeting. Its estimated policy value is higher than the no-intervention policy in every scenario, with all cross-seed confidence intervals for these differences above zero. Treat-all has a higher estimated policy value than the 30% model policy, although this comparison uses different intervention capacities. The T-Learner achieves lower individual treatment-effect prediction error than a constant-effect baseline in only 8 of 70 experiments for both MAE and RMSE.

These findings illustrate the distinction between intervention effectiveness and targeting effectiveness. The current model produces positive estimated gains relative to no intervention but does not establish that its customer ranking improves allocation efficiency over random targeting. The study provides a reproducible synthetic benchmark for further research into uplift modelling and policy evaluation in banking contexts.

**Keywords:** causal inference; uplift modelling; heterogeneous treatment effects; T-Learner; doubly robust estimation; policy evaluation; banking; synthetic data; repayment intervention.

---

## 1. Introduction

Predictive modelling is widely relevant to financial services, including the identification of customers who may experience repayment difficulties. A conventional predictive model estimates the probability of an outcome under the observed data-generating process. Such a prediction does not necessarily reveal whether a particular customer would benefit from receiving an intervention.

This distinction matters when an institution has limited capacity to provide supportive repayment interventions. A model that identifies customers with a high probability of repayment may select customers who would repay without assistance. Conversely, a customer with a lower baseline repayment probability may experience a larger incremental benefit from an intervention.

Uplift modelling seeks to estimate this incremental treatment effect. In the potential-outcomes framework, the individual treatment effect is defined as the difference between the potential outcome under treatment and the potential outcome under control. Since only one potential outcome is observed for each individual, estimating heterogeneous treatment effects requires causal assumptions and appropriate statistical methods.

Accurate treatment-effect prediction, however, does not automatically produce a better intervention policy. A model may have imperfect individual treatment-effect predictions but still rank customers usefully. Equally, improvements in prediction metrics do not necessarily translate into improved policy value.

This study investigates that relationship through a controlled synthetic banking environment. It evaluates a Random Forest T-Learner across multiple treatment-effect structures and compares the resulting intervention policy with alternative allocation strategies.

The study focuses on supportive repayment interventions and uses synthetic data exclusively. It does not use real customer records, make lending decisions, or establish the effectiveness of any intervention in a live banking environment.

### 1.1 Research question

The central research question is:

**Can machine-learning-based uplift modelling improve the allocation of supportive repayment interventions under limited intervention capacity?**

The investigation is organized around five questions:

- **RQ1:** How accurately can a machine-learning T-Learner estimate heterogeneous treatment effects across different synthetic banking scenarios?
- **RQ2:** Does model-based targeting produce greater policy value than random targeting when both policies intervene with the same proportion of customers?
- **RQ3:** Does a capacity-constrained model-targeting policy produce greater estimated policy value than a policy that provides no intervention?
- **RQ4:** How does uplift-model performance change across different treatment-effect structures and treatment-assignment mechanisms?
- **RQ5:** Does improved individual treatment-effect prediction translate into better intervention-policy performance?

### 1.2 Research contributions

The study contributes:

1. A reproducible synthetic banking environment for causal and uplift-modelling experiments.
2. A multi-scenario experimental framework for evaluating heterogeneous treatment-effect estimation.
3. A doubly robust policy-evaluation workflow using paired customer-level comparisons.
4. A multi-seed analysis distinguishing within-test-set uncertainty from variation across simulation runs.
5. An empirical investigation of the relationship between treatment-effect prediction accuracy and intervention-policy value.

These contributions are evaluated against the implemented experiments and their results.

---

## 2. Background and Related Work

### 2.1 Potential outcomes and causal inference

The potential-outcomes framework represents the outcomes that could occur under different treatment conditions. For an individual with covariates \(X_i\), let \(Y_i(1)\) represent the outcome under treatment and \(Y_i(0)\) the outcome under control.

The individual treatment effect is:

\[
\tau(X_i)=E[Y_i(1)-Y_i(0)\mid X_i].
\]

Only one potential outcome is observed for an individual. Estimation therefore depends on assumptions about treatment assignment, consistency, exchangeability, and positivity.

### 2.2 Heterogeneous treatment effects and uplift modelling

Uplift modelling aims to estimate how treatment changes an outcome for individuals or subgroups. Unlike conventional outcome prediction, its objective is to estimate differences between potential outcomes.

Meta-learners provide a flexible framework for estimating heterogeneous treatment effects using general-purpose machine-learning algorithms. The T-Learner independently estimates the outcome under treatment and control and calculates their difference. Its flexibility makes it useful as a baseline approach, although its performance depends on the quality of both outcome models.

### 2.3 Policy evaluation

An estimated treatment-effect model is often used to construct a policy that assigns treatment according to predicted benefit. Policy evaluation asks whether the resulting allocation improves expected outcomes relative to alternative policies.

Doubly robust estimators combine outcome-model predictions with inverse-propensity-weighted residual corrections. Under suitable identification conditions, this construction can remain consistent when either the outcome regression or the propensity model is correctly specified.

Policy evaluation is distinct from individual treatment-effect prediction. The former assesses the expected outcome under a decision rule; the latter assesses how closely estimated individual effects match the underlying treatment effects.

---

## 3. Synthetic Data and Experimental Design

### 3.1 Data generation

The study uses a synthetic banking customer dataset. Each observation represents a simulated customer with five covariates:

- Monthly income.
- Outstanding balance.
- Days past due.
- Prior missed payments.
- Credit utilization.

Treatment represents assignment to a supportive repayment intervention. The binary outcome represents repayment within 30 days.

The synthetic data generator also provides the true individual treatment effect, `true_ite`. This variable is used exclusively for evaluation. It is not included as a model feature and is not used for hyperparameter selection.

### 3.2 Experimental scenarios

Seven data-generating scenarios are evaluated:

1. Baseline.
2. Weak effect.
3. Strong heterogeneity.
4. Constant effect.
5. Heterogeneous assignment.
6. Moderate heterogeneity.
7. High heterogeneity matched.

The scenarios represent different treatment-effect structures and assignment conditions. The moderate- and high-heterogeneity matched scenarios are designed to vary treatment-effect heterogeneity while preserving the baseline average treatment effect for corresponding simulated customer characteristics and seeds.

### 3.3 Multi-seed design

Each scenario is evaluated using ten random seeds:

`11, 22, 33, 44, 55, 66, 77, 88, 99, 111`.

Each scenario-seed experiment generates 10,000 observations. The complete experiment therefore consists of 70 scenario-seed runs.

### 3.4 Data splitting

Each dataset is divided into:

- Training data: 70%.
- Validation data: 15%.
- Test data: 15%.

Candidate T-Learners are fitted using the training subset. Hyperparameter selection uses the validation subset. The selected model is subsequently refitted using the combined training and validation observations.

Final policy evaluation is performed on the untouched test subset. The true individual treatment effects are excluded from training and model selection.

---

## 4. Treatment-Effect Estimation

### 4.1 Random Forest T-Learner

The study implements a T-Learner using two Random Forest outcome models.

One model estimates the expected outcome under treatment:

\[
\hat{\mu}_1(x)=\widehat{E}[Y\mid X=x,T=1].
\]

The other estimates the expected outcome under control:

\[
\hat{\mu}_0(x)=\widehat{E}[Y\mid X=x,T=0].
\]

The estimated individual treatment effect is:

\[
\hat{\tau}(x)=\hat{\mu}_1(x)-\hat{\mu}_0(x).
\]

The outcome models are fitted separately using the corresponding treatment groups. The implementation uses a Random Forest configuration with 200 estimators, a candidate minimum leaf size, a fixed random state, and parallel execution.

### 4.2 Hyperparameter selection

The candidate minimum leaf sizes are:

\[
\{20,50,100,200\}.
\]

Each candidate is evaluated using validation-set doubly robust policy value. The selected configuration is the one with the highest validation policy value.

The validation set is used for model selection; the independent test set is reserved for final evaluation. This separation reduces the risk of reporting performance measured on data used to select the model.

### 4.3 Constant-effect baseline

A constant-effect baseline provides a reference for individual treatment-effect prediction. It assigns the same estimated treatment effect to every test observation.

For randomized scenarios, the baseline uses the difference in observed treatment-group and control-group outcome means from the development data. For the heterogeneous-assignment scenario, it uses an inverse-propensity-weighted average treatment-effect estimate.

The T-Learner and constant-effect baseline are compared using MAE and RMSE against synthetic ground truth.

---

## 5. Intervention Policy Construction

The primary model-based policy selects the 30% of test customers with the highest predicted treatment effects.

Let \(\pi(X_i)\) denote the policy decision:

\[
\pi(X_i)=
\begin{cases}
1 & \text{if customer }i\text{ is selected for intervention},\\
0 & \text{otherwise}.
\end{cases}
\]

The targeting fraction is fixed at 30%.

### 5.1 Comparison policies

Three alternative policies are evaluated:

**Random targeting:** A randomly selected 30% of test customers receive the intervention. The random policy uses a reproducible seed derived from the experimental seed.

**Treat-none:** No customers receive the intervention:

\[
\pi(X_i)=0.
\]

**Treat-all:** Every customer receives the intervention:

\[
\pi(X_i)=1.
\]

All policies are evaluated on the same test observations.

The primary comparison is model targeting versus random targeting because both use the same 30% intervention capacity. Treat-none provides a no-intervention reference. Treat-all is an additional reference rather than a capacity-matched alternative because it intervenes on 100% of customers.

---

## 6. Doubly Robust Policy Evaluation

### 6.1 Treatment propensity

The treatment propensity is:

\[
e(X_i)=P(T_i=1\mid X_i).
\]

For randomized scenarios, the evaluation uses a propensity of 0.5.

For the heterogeneous-assignment scenario, the evaluation calculates propensity using the known treatment-assignment mechanism from the synthetic data generator. This mechanism is based on simulated financial-stress characteristics, including days past due, prior missed payments, and credit utilization.

Using the known propensity is appropriate for this controlled simulation. It should not be interpreted as evidence that propensity scores would be known in an observational banking dataset.

### 6.2 Policy-value estimator

Let:

- \(\pi(X_i)\) be the policy decision.
- \(\hat{\mu}_1(X_i)\) be the estimated outcome under treatment.
- \(\hat{\mu}_0(X_i)\) be the estimated outcome under control.
- \(T_i\) be the observed treatment.
- \(Y_i\) be the observed outcome.
- \(e(X_i)\) be the treatment propensity.

The policy-specific outcome prediction is:

\[
\hat{\mu}_{\pi}(X_i)=
\pi(X_i)\hat{\mu}_1(X_i)
+
(1-\pi(X_i))\hat{\mu}_0(X_i).
\]

The doubly robust contribution is:

\[
\begin{aligned}
\hat{\phi}_i(\pi)
=&\ \hat{\mu}_{\pi}(X_i)\\
&+
\frac{\mathbb{1}(T_i=\pi(X_i))}
{P(T_i=\pi(X_i)\mid X_i)}
\left[Y_i-\hat{\mu}_{T_i}(X_i)\right].
\end{aligned}
\]

Equivalently, the contribution can be written as:

\[
\begin{aligned}
\hat{\phi}_i(\pi)=
&\ \pi(X_i)
\left[
\hat{\mu}_1(X_i)+
\frac{T_i}{e(X_i)}
(Y_i-\hat{\mu}_1(X_i))
\right]\\
&+(1-\pi(X_i))
\left[
\hat{\mu}_0(X_i)+
\frac{1-T_i}{1-e(X_i)}
(Y_i-\hat{\mu}_0(X_i))
\right].
\end{aligned}
\]

The estimated policy value is:

\[
\hat{V}(\pi)=
\frac{1}{n}\sum_{i=1}^{n}\hat{\phi}_i(\pi).
\]

The estimator combines an outcome-model component with an inverse-propensity-weighted residual correction. Under the usual identification conditions, doubly robust estimation can remain consistent if either the outcome model or the propensity model is correctly specified.

In this experiment, the propensity is supplied by the known simulation mechanism. Doubly robust estimation does not eliminate all sources of bias or uncertainty; validity still depends on the causal identification assumptions and the quality of the nuisance estimates.

---

## 7. Paired Policy Comparisons and Uncertainty

### 7.1 Paired policy differences

Policy comparisons use customer-level doubly robust contributions calculated on the same test observations.

For policies \(A\) and \(B\), define:

\[
\hat{d}_i=\hat{\phi}_i(A)-\hat{\phi}_i(B).
\]

The estimated paired policy-value difference is:

\[
\hat{\Delta}_{A,B}=
\frac{1}{n}\sum_{i=1}^{n}\hat{d}_i.
\]

The standard error is:

\[
SE(\hat{\Delta}_{A,B})=
\frac{s_d}{\sqrt{n}},
\]

where \(s_d\) is the sample standard deviation of the paired contributions.

A positive difference favours policy \(A\); a negative difference favours policy \(B\). Pairing accounts for the shared evaluation observations rather than treating the policy estimates as independent.

### 7.2 Within-seed uncertainty

For individual scenario-seed evaluations, the 95% normal-approximation confidence interval is:

\[
\hat{\Delta}_{A,B}
\pm 1.96SE(\hat{\Delta}_{A,B}).
\]

Policy-value intervals are calculated analogously from the individual policy contributions.

These intervals describe uncertainty within an individual test-set evaluation, conditional on the fitted development models and evaluation procedure.

### 7.3 Cross-seed uncertainty

For each scenario, the study aggregates paired policy differences across ten seeds.

Let \(\bar{\Delta}\) be the mean difference, \(s_{\Delta}\) its sample standard deviation, and \(m=10\) the number of seeds.

The cross-seed standard error is:

\[
SE_{\text{seed}}=
\frac{s_{\Delta}}{\sqrt{m}}.
\]

The 95% Student's t confidence interval is:

\[
\bar{\Delta}
\pm t_{0.975,m-1}SE_{\text{seed}}.
\]

The degrees of freedom are nine.

Within-seed and cross-seed confidence intervals describe different sources of variation and are not interchangeable. A confidence interval containing zero does not establish equivalence between policies.

---

## 8. Evaluation Metrics

### 8.1 Individual treatment-effect prediction

Predicted treatment effects are compared with synthetic ground truth using:

**Mean Absolute Error:**

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}
|\hat{\tau}_i-\tau_i|.
\]

**Root Mean Squared Error:**

\[
RMSE=
\sqrt{\frac{1}{n}\sum_{i=1}^{n}
(\hat{\tau}_i-\tau_i)^2}.
\]

**Pearson correlation:** Measures the linear association between predicted and true treatment effects. It is undefined when either vector has zero variance; these cases are recorded as missing rather than assigned artificial values.

### 8.2 Policy evaluation

The policy metrics include doubly robust policy value, paired policy-value differences, paired standard errors, within-seed confidence intervals, cross-seed mean differences, and cross-seed Student's t confidence intervals.

These metrics evaluate a different objective from individual treatment-effect prediction.

---

## 9. Experimental Results

### 9.1 Model targeting versus random targeting

Table 1 reports the mean paired policy-value difference between model targeting and random targeting across ten seeds. A positive difference favours model targeting.

**Table 1. Model targeting minus random targeting**

| Scenario | Mean difference | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | -0.00018 | -0.00779 | 0.00742 |
| Constant effect | -0.00276 | -0.01127 | 0.00575 |
| Heterogeneous assignment | 0.00389 | -0.00214 | 0.00992 |
| High heterogeneity matched | 0.00112 | -0.01318 | 0.01543 |
| Moderate heterogeneity | -0.00890 | -0.01889 | 0.00109 |
| Strong heterogeneity | 0.00344 | -0.00273 | 0.00962 |
| Weak effect | -0.00391 | -0.01265 | 0.00483 |

All seven cross-seed confidence intervals include zero. Consequently, the experiments do not establish statistically significant superiority of model targeting over random targeting in any evaluated scenario.

The model-targeting policy has a higher estimated value than random targeting in 33 of the 70 individual experiments. This does not establish consistent improvement across seeds.

The findings indicate that the current T-Learner does not demonstrate reliable superiority over random targeting under the tested experimental conditions.

![Figure 1. Model targeting versus random targeting](figures/figure_1_model_vs_random.png)

### 9.2 Model targeting versus no intervention

Table 2 reports the mean paired policy-value difference between model targeting and treat-none. A positive difference favours model targeting.

**Table 2. Model targeting minus treat-none**

| Scenario | Mean difference | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | 0.03110 | 0.02526 | 0.03694 |
| Constant effect | 0.01559 | 0.01104 | 0.02014 |
| Heterogeneous assignment | 0.03142 | 0.02509 | 0.03774 |
| High heterogeneity matched | 0.03088 | 0.01875 | 0.04301 |
| Moderate heterogeneity | 0.02244 | 0.01384 | 0.03104 |
| Strong heterogeneity | 0.06088 | 0.05404 | 0.06773 |
| Weak effect | 0.00727 | 0.00205 | 0.01249 |

All seven cross-seed confidence intervals are above zero. The top-30% model-targeting policy therefore has a positive estimated policy-value gain relative to no intervention in every tested scenario.

The largest mean gain occurs in the strong-heterogeneity scenario, at approximately 0.06088.

These results support the usefulness of evaluating intervention policies against a no-intervention baseline. They do not establish that machine-learning targeting is better than random allocation of the same capacity.

![Figure 2. Model targeting versus no intervention](figures/figure_2_model_vs_no_intervention.png)

### 9.3 Model targeting versus treat-all

Table 3 reports the mean paired policy-value difference between model targeting and treat-all. A negative difference favours treat-all.

**Table 3. Model targeting minus treat-all**

| Scenario | Mean difference | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| Baseline | -0.05775 | -0.07116 | -0.04435 |
| Constant effect | -0.04153 | -0.05218 | -0.03089 |
| Heterogeneous assignment | -0.05452 | -0.06497 | -0.04406 |
| High heterogeneity matched | -0.05515 | -0.07041 | -0.03989 |
| Moderate heterogeneity | -0.06493 | -0.07842 | -0.05144 |
| Strong heterogeneity | -0.11731 | -0.12140 | -0.11322 |
| Weak effect | -0.01808 | -0.02970 | -0.00646 |

All seven confidence intervals are below zero. Treat-all has a higher estimated policy value in every scenario.

However, this comparison does not hold intervention capacity constant. Model targeting intervenes on 30% of customers, while treat-all intervenes on 100%. The result is therefore a reference comparison, not evidence that treat-all is a more efficient allocation strategy.

![Figure 3. Model targeting versus treat-all](figures/figure_3_model_vs_treat_all.png)

### 9.4 Individual treatment-effect prediction

Across the 70 experiments, the T-Learner achieves lower MAE than the constant-effect baseline in 8 experiments. It also achieves lower RMSE in 8 experiments.

The model therefore does not consistently outperform the constant-effect baseline on individual treatment-effect prediction error.

Pearson correlation is undefined in some runs because one of the compared vectors has zero variance. The detailed results contain 10 undefined model correlations and 25 undefined baseline correlations. These are retained as missing values.

This result reinforces the distinction between individual treatment-effect prediction and policy evaluation. Neither metric should be treated as a substitute for the other.

### 9.5 Summary of findings

The experiments produce five principal findings:

1. The T-Learner does not demonstrate statistically significant superiority over random targeting in any of the seven scenarios.
2. Model targeting has a positive estimated policy-value gain over no intervention in all seven scenarios.
3. Treat-all has a higher estimated policy value than the 30% targeting policy, but requires substantially greater intervention capacity.
4. Individual treatment-effect prediction performance is inconsistent relative to the constant-effect baseline.
5. Strong heterogeneity produces the largest estimated gain over no intervention.

---

## 10. Discussion

### 10.1 Intervention effectiveness versus targeting effectiveness

The most important finding is the distinction between intervention effectiveness and targeting effectiveness.

The model-targeting policy has positive estimated gains relative to no intervention in every scenario. However, it does not demonstrate statistically significant superiority over random targeting under the same 30% capacity constraint.

These results suggest that a policy can have positive estimated value without establishing that its ranking of individual treatment effects improves allocation efficiency.

The distinction is important for applications in which interventions are resource-constrained. Demonstrating that an intervention may improve outcomes is not the same as demonstrating that a particular model identifies the customers who benefit most.

### 10.2 Prediction accuracy and policy value

The T-Learner outperforms the constant-effect baseline on MAE and RMSE in only 8 of 70 experiments for each metric.

The prediction results do not provide evidence of consistent individual treatment-effect accuracy improvements. The policy results likewise do not establish superiority over random targeting.

This illustrates why uplift models should be evaluated using policy-oriented metrics in addition to prediction error. A model's practical purpose is often to support decisions, and the value of those decisions must be evaluated directly.

### 10.3 Interpretation of treat-all

Treat-all achieves a higher estimated policy value than model targeting in every scenario. However, it intervenes on every customer rather than the 30% selected by the constrained policies.

The result cannot establish that treating everyone is operationally preferable. Intervention costs, staffing capacity, customer burden, and other consequences are not incorporated into the current policy-value objective.

A more informative future comparison would evaluate policies under a common budget or explicit intervention-cost constraint.

### 10.4 Scenario sensitivity

The strong-heterogeneity scenario produces the largest estimated gain over no intervention. Nevertheless, model targeting does not demonstrate statistically significant superiority over random targeting in that scenario.

This suggests that the presence of treatment-effect heterogeneity alone is insufficient to guarantee that the current estimator can exploit it effectively. Model specification, sample size, outcome noise, treatment assignment, and ranking quality may all influence policy performance.

---

## 11. Limitations

Several limitations should be considered when interpreting the findings.

**Synthetic data:** All observations are simulated. The results depend on the specified data-generating processes and do not establish effectiveness in real banking populations.

**Scenario coverage:** Seven designed scenarios cannot represent every possible repayment process, treatment mechanism, or source of heterogeneity.

**Number of seeds:** Ten seeds per scenario provide a useful repeated-simulation analysis but represent a limited sample of possible simulation runs.

**Model selection:** The study evaluates one principal uplift learner, the Random Forest T-Learner. Alternative meta-learners and causal machine-learning approaches may produce different results.

**Known propensity:** The evaluation uses the known treatment-assignment mechanism. In observational banking data, propensity scores would generally need to be estimated or justified through the study design.

**Intervention costs:** The policy-value objective does not incorporate financial intervention costs, staff time, operational constraints, or customer burden.

**Capacity:** The main comparison holds capacity constant at 30% for model and random targeting. The treat-all comparison uses 100% capacity.

**Uncertainty:** Within-seed confidence intervals use normal approximations. Cross-seed intervals summarize variation across the ten tested seeds. Neither should be interpreted as a guarantee of performance in a real population.

**External validity:** The results do not justify automated deployment or real-world banking decisions. Any future application would require appropriate experimentation, governance, privacy safeguards, fairness assessment, and operational validation.

---

## 12. Future Work

Several extensions could strengthen the research:

1. Compare T-Learner, S-Learner, and X-Learner approaches.
2. Evaluate causal forests and other heterogeneous treatment-effect estimators.
3. Investigate treatment-effect calibration and ranking quality.
4. Introduce intervention costs and explicit budget constraints.
5. Compare policies across multiple targeting-capacity levels.
6. Evaluate sensitivity to alternative treatment-assignment mechanisms.
7. Extend uncertainty analysis across additional simulation seeds.
8. Investigate fairness and subgroup policy performance.
9. Develop an interactive research-oriented decision-support application.

These extensions should be evaluated empirically before making claims about practical deployment.

---

## 13. Conclusion

This study presents a reproducible synthetic framework for evaluating machine-learning-based uplift modelling and intervention policies in a banking repayment context.

Across seven scenarios and 70 experiments, the Random Forest T-Learner policy produces positive estimated gains relative to no intervention. However, it does not demonstrate statistically significant superiority over random targeting under the same 30% intervention capacity. Its individual treatment-effect prediction performance is also inconsistent relative to a constant-effect baseline.

The central conclusion is that intervention effectiveness and targeting effectiveness are different objectives. A policy may have positive estimated value relative to doing nothing without demonstrating that its allocation decisions are better than random selection.

The results provide an initial benchmark rather than evidence of real-world banking effectiveness. Further work should investigate alternative uplift learners, cost-aware policy evaluation, capacity-matched comparisons, and broader experimental scenarios.

---

## 14. Reproducibility and Project Artifacts

The principal experiment is implemented in:

`examples/evaluate_scenario_multiseed.py`

The publication figure-generation script is:

`examples/create_publication_figures.py`

Detailed run-level results:

`research/scenario_multiseed_dr_selection_results.csv`

Aggregated scenario results:

`research/scenario_multiseed_dr_selection_summary.csv`

Expanded experimental interpretation:

`research/RESULTS.md`

Methodology documentation:

`docs/METHODOLOGY.md`

Publication figures are stored in `research/figures/` in PNG and PDF formats.

The complete experiment uses explicit random seeds, fixed scenario definitions, a consistent sample size, a fixed data-splitting procedure, defined model candidates, and reproducible random-policy generation.

The latest verified project test suite reports 70 passing tests. The project-wide Ruff checks also pass.

---

## References

Athey, S., & Imbens, G. W. (2016). Recursive partitioning for heterogeneous causal effects. *Proceedings of the National Academy of Sciences, 113*(27), 7353–7360.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), C1–C68.

Dudík, M., Langford, J., & Li, L. (2011). Doubly robust policy evaluation and learning. *Proceedings of the 28th International Conference on Machine Learning*.

Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences, 116*(10), 4156–4165.

Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika, 70*(1), 41–55.

Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology, 66*(5), 688–701.

Sharma, A., Kiciman, E., et al. (2019). DoWhy: An end-to-end library for causal inference. *arXiv preprint arXiv:2011.04216*.
