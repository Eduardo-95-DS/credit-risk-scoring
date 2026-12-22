# **Credit risk scoring**
## **Default prediction and credit policy for loan approval**

![Bad rate of each score band by quarter in the out-of-time set](img/bands_bad_rate_oot.png)

The notebook and the presentation are written in Brazilian Portuguese; this README summarizes them in English.

# **1. Business problem**
A large bank that lends to individuals wants to reduce default at the moment of credit approval. It has no strategy yet for using a model, and it left the definition of default to the data team.

The bank has 50,400 credit requests waiting for a decision (from 50,000 clients, February 2025) and the history of 211,944 past requests from 47,952 clients since February 2017: approved, rejected, cancelled and unused offers, with the installment payments of the approved ones and the clients' registration data.

Two deliverables:
- A model that estimates the probability of default of each request, using only what is known when the request is made.
- A credit policy that turns the score into a decision: approve, adjust the terms or reject.

# **2. Business assumptions**
- **Risk was learned on approved contracts only.** Only an approved contract has installments, so only it has a target. The 80,206 requests that were not approved (37.88%) stay out of the modelling table and no reject inference was done. Consequence: the score is meant to run after the bank's current filters, not in their place.
- **One bad contract does not condemn the client.** The modelling table has one row per contract, not per client: 64.60% of the clients with a bad contract also have a good one.
- **Some installments without a payment are recording failures.** They count as not late: 3,371 installments (0.21%), and 89.6% of those contracts kept paying afterwards.
- **No decision takes 7 days or more.** The data has the decision date and the weekday of the request, but not the request date. When the two weekdays match, the request is assumed to be on the decision day; the request hour then orders requests of the same client on the same date, so no row reads its own future.

# **3. Solution strategy**
- Step 01. Data description: types, nulls, duplicates and descriptive statistics of the four tables.

- Step 02. Cleaning and investigation: standardize the categorical columns and investigate each column for inconsistencies and input errors, fixing what has a source and turning the rest into nulls.

- Step 03. Target: choose the default definition from the data, with roll rates, bad rate by vintage and maturation curves. The target is **Over90 MOB12**: a contract is bad when any installment reaches 90 days past due within 12 months of the first due date.

- Step 04. Modelling table (ABT): one row per approved contract with a mature target, 100,834 contracts and 2,303 bads (2.28%). Contracts that leave the table still count in the client's history.

- Step 05. Feature engineering: features of the current request, of the client's past requests, of past payments and of the registration data. Every row sees only what existed before its own decision date.

- Step 06. Exploratory data analysis: univariate, bivariate and multivariate, deciding by effect size and not by p-value.

- Step 07. Data preparation: split in time (development set up to 2022, out-of-time set from January 2023 to February 2024) and preprocessing fitted only on the development set.

- Step 08. Feature selection: null and low-variance filters, Information Value, Boruta and one column per family of correlated columns. From 106 candidates to 20.

- Step 09. Machine learning modelling: five candidates, cross-validation with all contracts of a client in the same fold, and hyperparameter search with Optuna using a score that discounts overfitting.

- Step 10. Post-modelling: performance over time against a baseline, variable impact (SHAP), observed against predicted risk, stability (PSI), risk bands, a sanity test on the rejected requests, approval curve and calibration.

- Step 11. Credit policy: one decision per score band, measured on the out-of-time set, then applied to the 50,400 pending requests.

# **4. Top 3 data insights**
**Insight 01:** A 90-day delay is far more stable across vintages than a 30-day delay.
Following each vintage for 24 months, between 8.42% and 22.22% of the contracts reach 30 days past due, depending on the vintage, against 3.25% to 4.05% for 90 days. With the 90-day cut the model learns more about the client and less about the calendar. In 12 months, the target already sees 74% of the 90-day delay that appears in 24 months.

![Maturation curves for the three delay cuts, fixed cohort and by vintage](img/maturation_curves.png)

**Insight 02:** Having a history with the bank is the strongest signal.
Contracts with no previous request have a 3.36% bad rate; with one, 2.16%; with five, 0.81%. It holds in every year.

![Bad rate by number of previous requests](img/prior_requests_bad_rate.png)

**Insight 03:** Registration data does not separate good from bad payers.
Keeping one contract per client, no registration column is associated with the target. Its largest Cramér's V is 0.0217, against 0.0645 for the client's history. The signal is weak overall, which already pointed to a modest model.

# **5. Machine learning model applied**
Five candidates were compared on the development set with 5 stratified folds grouped by client. The tree models went through Optuna. The score used to choose is the validation AUC minus half of the gap between training and validation AUC, so a model is not rewarded for overfitting.

| Model name | Validation AUC | Gap | Score |
|-----------|---------|-----------|---------|
| LightGBM | 0.6466 | 0.0301 | 0.6315 |
| Logistic regression (C = 0.01) | 0.6293 | 0.0068 | 0.6259 |
| Random forest | 0.6405 | 0.0301 | 0.6254 |
| Gradient boosting (HistGradientBoosting) | 0.6427 | 0.0370 | 0.6242 |
| Logistic regression with WoE | 0.6339 | 0.0196 | 0.6241 |

# **6. Machine learning model performance**
The chosen algorithm was the **logistic regression**. LightGBM has the best score, but only 0.0056 above the logistic regression, below the 0.01 set beforehand as the minimum gain to trade readable coefficients for an ensemble.

One of the 20 selected features was unstable over time (PSI of 0.3104 in 2022) and was removed, at a cost of 0.0022 of validation AUC. The final model has 19 features.

The baseline is the number of previous requests used directly as a score, since the data has no current bank score to compare with.

| Set | Period | Contracts | Bad rate | Model AUC | Model KS | Baseline AUC | Baseline KS |
|-----------|---------|-----------|---------|---------|---------|---------|---------|
| Training (development) | 02/2017 to 12/2022 | 71,845 | 2.23% | 0.6335 | 0.2144 | 0.6064 | 0.1823 |
| Validation (5 folds) | 02/2017 to 12/2022 | 71,845 | 2.23% | 0.6266 | 0.2000 | 0.6064 | 0.1823 |
| Out-of-time | 01/2023 to 02/2024 | 28,989 | 2.42% | 0.6457 | 0.2385 | 0.6489 | 0.2380 |

The model does not overfit and does not lose performance in the out-of-time set. It beats the baseline in the development set and **ties with it in the out-of-time set**.

Other results of the post-modelling analysis:
- No variable dominates: the largest one, the loan term, has 17.67% of the SHAP impact. The client's history adds up to 67.46%.
- The population changed: 6 of the 19 variables and the score have a PSI of 0.25 or more in the out-of-time set, mostly because more clients now have a history.
- The order holds and the level does not: in the out-of-time set the observed bad rate is 1.40 times the predicted one (2.42% against 1.73%).

# **7. Business results**
The score was cut into three risk bands, using only the development set. In the out-of-time set the bands never cross in any of the 5 quarters (chart at the top).

| Band | Score | Decision | Contracts | Bad rate |
|--------|-----------|-----------|------------|--------------|
| 1 | up to 1.57% | Approve | 16,511 (56.96%) | 1.50% |
| 2 | 1.57% to 2.84% | Approve with adjusted terms | 7,633 (26.33%) | 3.04% |
| 3 | above 2.84% | Reject | 4,845 (16.71%) | 4.58% |

Rejecting band 3 removes **31.67% of the bad contracts** while rejecting **16.71% of the contracts**. The bad rate among the approved falls from **2.42% to 1.98%**.

In money: for each real of credit from a bad payer that is rejected, the policy rejects R$ 19.17 of credit from good payers. Whether that pays off cannot be answered with this data, which has neither the margin of a good contract nor the loss of a bad one.

The approval curve shows the same tie with the baseline: approving 70% of the contracts, the bad rate is 1.66% with the model and 1.69% with the baseline, both below the 2.42% of approving everyone.

![Approval curve in the out-of-time set: model against baseline](img/approval_curve.png)

For the delivery, the model was retrained on all 100,834 contracts with the same 19 features and scored the 50,400 pending requests: 53.82% approved, 44.95% approved with adjusted terms and 1.23% rejected. The retrained model has no test set, so the performance declared is the one above.

# **8. Conclusions**
A modest score (AUC of 0.65) is enough to split the portfolio into three ordered risk bands that stay ordered in a period the model never saw, and rejecting the riskiest band lowers the bad rate of the approved contracts from 2.42% to 1.98%.

The project also found the limits of that score, and they are part of the result:
- **It does not replace the bank's current filters.** Scored with the model, the requests the bank rejected look less risky than the approved ones (AUC of 0.2946 in the out-of-time period, where 0.5 would be no distinction). The model learned only from approved contracts.
- **A one-variable baseline ties with it** in the out-of-time set.
- **The probability is underestimated** in the out-of-time set, so the delivered probability of default is the observed bad rate of each band, not the model output.

![Mean score of rejected and approved requests](img/rejected_sanity.png)

# **9. Lessons learned**
- Define the target from the data (roll rate, vintages, maturation) before any modelling.
- Build every feature as of the decision date, so no row reads its own future.
- Compare the model with a simple baseline: a model can be good and still not beat it.
- Order and level are different things: a score can rank well and still need its probabilities corrected.

# **10. Next steps to improve**
**1.** Reject inference, so the score can also be used on the population the bank rejects today.

**2.** Retrain on a more recent window and monitor the PSI of the variables and of the score.

**3.** Review the delay features that enter the model together and share the effect, some of them with a sign against what was expected.

**4.** Simulate the adjusted terms of band 2 and bring the margin and loss figures needed to measure the policy in money.

# **Repository**
- [notebook.ipynb](notebook.ipynb): the whole project, from data description to the credit policy. If GitHub cannot render it because of its size, open it in [nbviewer](https://nbviewer.org/github/Eduardo-95-DS/credit-risk-scoring/blob/main/notebook.ipynb).
- [presentation.pdf](presentation.pdf): the slides used to present the project.
- [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock): the environment, managed with `uv` (Python 3.12).

The bank's data is not included, so the notebook is here to be read, with all outputs saved, and cannot be rerun from this repository alone.
