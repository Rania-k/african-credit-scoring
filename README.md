# Loan Default Prediction for African Digital Lenders

**End-to-end credit-risk modelling on the [Zindi African Credit Scoring Challenge](https://zindi.africa/competitions/african-credit-scoring-challenge) data: from data audit and EDA to leakage-safe modelling, model comparison and a cost-based lending decision.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-1E8C45)
![PyTorch](https://img.shields.io/badge/PyTorch-residual%20net-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## Headline results

| | |
|---|---|
| **0.88 ROC-AUC** | realistic, leak-free model using only what a lender knows at approval time |
| **61% of defaults** | caught in the riskiest 10% of loans (80% in the riskiest 20%) |
| **65% of defaults caught, 87% of applicants approved** | with a cut-off chosen on expected cost instead of F1, cutting expected losses by about 83% on the hold-out |
| **Reason codes for every decision** | SHAP explanations of each individual score |
| **Leak found and documented** | the repayment amount carries post-default fees; it inflates the competition score to 0.994 ROC-AUC |

![SHAP summary](reports/figures/12_shap_summary.png)

## The problem

Digital lenders in Africa approve thousands of small, short-term loans with little credit history to go on. A missed default costs the lender the principal; wrongly rejecting a good borrower costs revenue and excludes someone from credit. The task: **predict whether a loan will default** (`target = 1`) from loan terms, lender, timing and the borrower's history.

What makes it hard:

* **Severe imbalance:** only about 2% of loans default, so accuracy is meaningless.
* **Distribution shift:** the test set includes a country (Ghana) that never appears in training.
* **Time drift:** the default rate changes across disbursement months.
* **Co-funded loans:** one loan can appear several times, once per lender.
* **A leaking column:** the repayment amount seems to include penalties recorded after default (see Results).

## Approach

```
Train.csv ─► data audit ─► EDA ─► feature engineering (target-free, past-only)
          └─► stratified 80/20 split
                 ├─ 80% development ─► 5-fold CV ─► model choice + decision threshold
                 └─ 20% hold-out    ─► touched once for the final report
          └─► out-of-time check (train on oldest 80%, test on newest 20%)
```

| Step | What is done |
|---|---|
| **Data quality audit** | duplicate IDs, repeated loan IDs (co-funding), zero amounts, repayment below principal, date sanity, train vs test country and lender shift |
| **EDA** | target imbalance, default rate by loan type, lender and new vs repeat borrowers, amount / price / duration distributions, default rate over time, feature correlations, PCA view of class overlap |
| **Feature engineering** | log amounts, implied price of credit (markup), cost per day, term length, lender funding shares, calendar features, and **past-only borrower history** (previous loans, days since last loan, size vs. their usual loan) |
| **Leakage-safe preprocessing** | scikit-learn / imbalanced-learn pipelines; cross-fitted `TargetEncoder` for loan type, lender and country (unseen categories fall back to the global rate); imputation and scaling fit on training folds only; SMOTE applied **inside** the training fold |
| **Models** | Logistic Regression (balanced class weights), XGBoost (threshold tuning), XGBoost on approval-time features only, residual neural network in PyTorch (residual blocks, LayerNorm, LeakyReLU, dropout, early stopping, SMOTE) wrapped as a scikit-learn estimator |
| **Evaluation** | ROC-AUC, PR-AUC, F1, precision, recall; loan-grouped splits; thresholds chosen on out-of-fold predictions; ROC and PR curves; confusion matrix; out-of-time validation |
| **Interpretation** | permutation importance, SHAP summary and per-loan reason codes, probability calibration (reliability curve, isotonic), risk deciles and lift, expected-cost cut-off with explicit loss assumptions (LGD) |

## Results

All numbers come from running the notebook on the real competition data (68,654 labelled loans, 1.8% default rate). The hold-out is 20% of labelled loans, **grouped by loan** so co-funded rows never straddle a split, and it was never used for training, model choice or threshold choice.

| Model | CV ROC-AUC | CV PR-AUC | Hold-out ROC-AUC | Hold-out PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| **XGBoost, approval-time features only** (realistic model) | **0.880 ± 0.005** | **0.231 ± 0.028** | **0.883** | **0.221** | 0.260 | 0.299 | 0.230 |
| *Competition setting, all columns including the leaking one:* | | | | | | | |
| XGBoost (best on the leaderboard metric) | 0.997 ± 0.002 | 0.926 ± 0.014 | 0.994 | 0.933 | 0.845 | 0.815 | 0.877 |
| Residual NN (PyTorch) + SMOTE | 0.991 ± 0.005 | 0.869 ± 0.012 | 0.990 | 0.895 | 0.824 | 0.842 | 0.806 |
| Logistic Regression | 0.988 ± 0.002 | 0.688 ± 0.039 | 0.989 | 0.718 | 0.628 | 0.626 | 0.631 |

A random classifier has PR-AUC equal to the default rate (about 0.018), so the realistic model's 0.22 is 12 times better than chance. Its F1 is low because F1 is the wrong target for this decision; the cost-based cut-off below is what a lender would use.

**Out-of-time check** (train on the oldest 80% of loans, test on the newest 20%, where the default rate doubles to 3.9%):

| Model | Random hold-out PR-AUC | Out-of-time PR-AUC | Out-of-time ROC-AUC |
|---|---|---|---|
| XGBoost | 0.933 | 0.581 | 0.939 |
| XGBoost, approval-time features only | 0.221 | 0.155 | 0.813 |

### Key finding: the leaderboard score relies on a leaking column

During EDA I found that `Total_Amount_to_Repay` is far higher for loans that defaulted. For the main 7-day product, the median markup is about 41% for defaults against under 1% for repaid loans. That is not how loans are priced. The amount was very likely recorded **after** the loan ran and includes late fees. Permutation importance confirms that the competition models lean almost entirely on it:

![Permutation importance](reports/figures/09_permutation_importance.png)

The column is also in the test file, so using it is legitimate for the leaderboard. A lender deciding on a new application would not have it, though. So I report a second model trained only on what is known at approval time. Its PR-AUC of 0.22 (12 times the base rate) is the realistic credit-scoring performance on this data, and it is the model used for the business analysis.

| | |
|---|---|
| ![Default rate by segment](reports/figures/02_default_rate_by_segment.png) | ![ROC and PR curves](reports/figures/07_roc_pr_curves.png) |
| ![Risk deciles](reports/figures/10_risk_deciles.png) | ![Expected cost curve](reports/figures/11_cost_curve.png) |

## Explainability: reason codes and calibration

SHAP splits each loan's score into feature contributions. The global picture is sensible from a credit point of view: a long repayment track record lowers risk most; a few loan products, long terms and loans much larger than the customer's usual size push it up; and more recent loans are riskier, which matches the drift seen over time.

Each score also comes with **reason codes**, the basis for explaining a decline to an applicant. Two examples from the hold-out set:

| Loan | Predicted risk | Outcome | Top reasons pushing risk up |
|---|---|---|---|
| Highest-risk loan (declined) | 93.7% | default | high-default loan product (`Type_2`); 240-day term; first loan with this customer |
| Missed default | 0.1% | default | loan 2.7 times the customer's usual size, but outweighed by a long clean track record |

![SHAP waterfall](reports/figures/13_shap_waterfall_example.png)

**Calibration:** the realistic model's probabilities are already well calibrated (mean prediction 1.80% against an observed 1.84%), and isotonic calibration does not change the Brier score. The SMOTE network and class-weighted logistic regression output inflated probabilities and would need calibration before use in pricing.

![Calibration](reports/figures/14_calibration.png)

## Business interpretation

These use the **approval-time model**, the one a lender could actually run.

* **It ranks risk well:** its riskiest 10% of loans contain **61%** of all defaults, and the riskiest 20% contain **80%**. That supports approve / manual review / decline bands.
* **The cut-off is a business decision, not an F1 decision.** With a missed default costing 60% of the principal (LGD) and a rejected good borrower costing the lost interest:

| Policy | Approval rate | Defaults caught | Expected cost on hold-out |
|---|---|---|---|
| Approve everyone | 100% | 0% | 24.2 M |
| Best-F1 threshold | 98.6% | 23% | 9.2 M |
| **Minimum expected cost** | **86.7%** | **65%** | **4.1 M** |

* **It drifts:** performance drops on the newest loans, where defaults doubled, so a production model would need monitoring and regular retraining.

## What I fixed from my competition versions

This repo merges two earlier notebooks of mine. Rebuilding them properly meant fixing real problems. The old validation F1 of 0.96 to 0.97 became 0.845 on a clean hold-out.

| Issue in the earlier versions | Effect | Fix here |
|---|---|---|
| **SMOTE ran before the train/validation split** (both versions) | Synthetic defaults built from the same real defaults ended up in training *and* validation, and validation was 50% defaults instead of about 2%. Reported validation F1 of about 0.96 to 0.97 was inflated. | SMOTE runs inside an `imblearn` pipeline, on the training fold only. Validation and hold-out keep the real class balance. |
| **Merges that never applied:** `for dataset in [train, test]: dataset = dataset.merge(...)` | Rebinding the loop variable does not change `train`/`test`, so the customer, loan-type and risk-score features were silently missing. | Features are built by functions that return new frames, with row-count assertions. |
| **Target-encoded country and lender risk computed on the full training set** | Each row's own label leaks into its feature. | Cross-fitted `TargetEncoder` inside the pipeline. |
| **Customer aggregates over all loans, including future ones** | Look-ahead bias: features a lender could not know at approval time. | Borrower history uses only loans disbursed **before** the current one. |
| **IDs used as numeric features** (`customer_id`, `tbl_loan_id`) | The model can memorise identifiers. | Identifiers are excluded. |
| **Co-funded loans split across train and validation** | The same loan, with the same outcome, appeared on both sides. | Splits and CV folds are grouped by `tbl_loan_id`. |
| **A post-outcome column treated as a normal feature** | Very high scores that would not survive deployment. | Flagged in EDA; a separate approval-time model is reported next to the competition model. |
| **Scaler/imputer fit on train + test together** and threshold tuned on the validation set it was reported on | Optimistic estimates. | Fit on training folds only; threshold chosen on out-of-fold predictions and applied once to the hold-out. |
| **Unshuffled mini-batches, `Sigmoid` + `BCELoss`** in the PyTorch net | Slower, less stable training. | Shuffled batches every epoch, `BCEWithLogitsLoss`, AdamW, learning-rate scheduling and early stopping on PR-AUC. |

## Skills demonstrated

| Area | Evidence in this project |
|---|---|
| **Data analysis** | data quality audit, segment analysis, time trends, clear charts saved for reporting |
| **Data science / ML** | feature engineering, cross-validation design, model comparison, threshold tuning, imbalance handling (weights, threshold, SMOTE) |
| **Deep learning** | custom residual network in PyTorch with a scikit-learn-compatible wrapper |
| **ML engineering** | reproducible pipelines, no leakage, config via environment variables, synthetic-data smoke test |
| **Credit risk** | PD-style scoring, spotting a post-outcome variable, reason codes (adverse action), calibration, risk deciles and lift, out-of-time validation, LGD-based expected-cost cut-off, distribution shift awareness |
| **Communication** | business framing of every metric, honest reporting of what was fixed |

## Repository structure

```
.
├── notebooks/
│   └── credit_scoring.ipynb       # the full analysis
├── scripts/
│   └── make_synthetic_data.py     # synthetic look-alike data for smoke tests
├── data/                          # put Train.csv and Test.csv here (not committed)
├── reports/                       # results.csv, results.md and figures (generated)
├── submissions/                   # submission.csv (generated, not committed)
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/Rania-k/african-credit-scoring.git
cd african-credit-scoring
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download `Train.csv` and `Test.csv` from the [competition data page](https://zindi.world/competitions/african-credit-scoring-challenge/data) (free Zindi account) into `data/`. See [data/README.md](data/README.md).
2. Run the notebook:

```bash
jupyter lab notebooks/credit_scoring.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_scoring.ipynb
```

Outputs: `reports/results.md`, `reports/figures/*.png`, `submissions/submission.csv`. A full run takes about 5 to 15 minutes on a laptop CPU, mostly the neural network. In Jupyter, use **Kernel → Restart & Run All** so the cells run in order.

**No data? Smoke test with synthetic data** (numbers are meaningless):

```bash
python scripts/make_synthetic_data.py
CREDIT_DATA_DIR=data/synthetic CREDIT_N_FOLDS=3 CREDIT_NN_EPOCHS=5 jupyter nbconvert --to notebook --execute notebooks/credit_scoring.ipynb --output /tmp/smoke.ipynb
```

## Next steps

* Join the competition's macro-economic indicators by country and year.
* Leave-one-country-out validation to measure transfer to new markets.
* Population stability index (PSI) monitoring for drift.

## Acknowledgements

Data: [Zindi](https://zindi.africa) African Credit Scoring Challenge. Used under the competition rules and not redistributed here.

---

**Rania Kherba** · [GitHub](https://github.com/Rania-k) · see also [MENA Macro Database / Monitor](https://github.com/Rania-k/Mena_Macro_Database)
