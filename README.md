# Credit Risk Pipeline: Feature Engineering, Selection and Model Benchmarking

`credit_risk_pipeline.py` Credit dataset. It compares three models:

| Model | Role | How it sees the data |
|---|---|---|
| **Logistic regression** | Benchmark: simple and fully explainable | Clipped, log-transformed and MinMax-scaled numbers, plus one-hot encoded categories |
| **XGBoost** | Gradient-boosted trees | Raw values; categories handled natively; missing values learned |
| **CatBoost** | Gradient-boosted trees with ordered target statistics | Raw values; categories passed as text |

All three use the same features, the same train/test split and the same cross-validation design, so the comparison is fair.

---

## How to run

```bash
pip install duckdb pandas numpy scipy scikit-learn xgboost catboost plotly joblib streamlit

python credit_risk_pipeline.py --parquet-dir data/parquet         # full run, results saved to outputs/
python credit_risk_pipeline.py --fast                              # smoke test: 3 candidates, 3 folds
streamlit run credit_risk_pipeline.py                              # UI: run the pipeline or load the last run
```


**Runtime:** on the full data (about 5K applicants) with the defaults (12 candidates × 5 folds), expect roughly 20 to 60 minutes. 

---

## Section by section

### 0. Configuration
Every threshold is in one `PipelineConfig` dataclass, including IV cut-offs, the correlation limit, CV folds, search size and the business lists. The settings used are saved with each run, so every result can be reproduced.

### 1. Data loading
DuckDB creates one view per Parquet file. File names are mapped to standard table names, so `application_train_sample.parquet`

### 2. Data profiling and quality
- **Table profile:** rows and columns for each table.
- **Column profile:** type, missing %, distinct count, minimum and maximum, the most common value, and how often the **365243** placeholder appears. 365243 days is about 1,000 years; the dataset uses it to mean "not applicable", and it is common in `DAYS_EMPLOYED` for pensioners.

### 3. Feature engineering
Each child table is **grouped to one row per applicant (`GROUP BY SK_ID_CURR`), then `LEFT JOIN`ed** to `application_train`. Applicants with no history are kept, with missing values. The code checks that the row count is unchanged after the joins. If it changes, a join is duplicating applicants and the run stops.

| Source | Features (examples) | Why |
|---|---|---|
| application_train | `AGE_YEARS`, `YEARS_EMPLOYED`, `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_ANNUITY_RATIO`, `GOODS_CREDIT_RATIO`, `INCOME_PER_PERSON`, `EXT_SOURCE_MEAN` | Affordability and repayment burden matter more than raw amounts |
| bureau | `BUR_N_LOANS`, `BUR_N_ACTIVE`, `BUR_TOTAL_DEBT`, `BUR_TOTAL_OVERDUE`, `BUR_MAX_DAYS_OVERDUE`, `BUR_DEBT_CREDIT_RATIO` | Indebtedness and delinquency at other lenders |
| previous_application | `PREV_N_APPS`, `PREV_REFUSED_RATE`, `PREV_N_APPROVED`, `PREV_CREDIT_APPLICATION_RATIO` | How this lender treated the applicant before |
| credit_card_balance | `CC_AVG_UTILIZATION`, `CC_MAX_UTILIZATION`, `CC_MAX_DPD` | Revolving credit stress (maxed-out cards) |
| After the join | `FLAG_NO_BUREAU_HISTORY`, `FLAG_NO_PREVIOUS_HISTORY`, `CREDIT_HISTORY_TYPE` | Thin-file applicants behave differently |

### 4. Transformation and split
- **365243 placeholder:** in every numeric column, 365243 is set to missing, and a **Yes/No category column `COLUMN_IS_365243`** is added so the information isn't lost. `DAYS_EMPLOYED` already has `FLAG_EMPLOYED_PLACEHOLDER`, so it gets no duplicate.
- **Types:** numeric columns become `float64`, so pandas nullable `<NA>` values become ordinary `NaN`. This prevents the CatBoost `<NA>` error. Text columns become plain text with `NaN` for missing.

### 5. Exploratory data analysis
These are computed on training rows only: the target balance, missing-value ranking, a numeric summary with skew and 1st/99th percentiles, and a 20,000-row sample for distribution plots. The plots are in the Streamlit view:
- Most-missing columns
- Each feature's distribution split by default vs no default, or the default rate per category
- WOE charts
- A correlation heatmap

### 6. Feature selection: the five-step funnel

Everything here is fitted on **training rows only**, to avoid leaking test information into the choice of features.

| Step | Rule (default) | What it removes | Why |
|---|---|---|---|
| **1. Quality filter** | Drop columns that are constant, or more than 95% missing | Columns with no usable variation | They cannot separate good from bad borrowers. The 365243 flags created in section 4 enter here as candidates |
| **2. IV and WOE** | Keep IV ≥ 0.02. Flag IV > 0.5 for leakage review (optionally drop) | Features with no predictive power | IV is the standard credit-risk measure of how well a feature separates defaulters |
| **3. Spearman / mutual information** | Keep if \|Spearman\| ≥ 0.01 **or** MI ≥ 0.001 | Features with no signal by either measure | Spearman catches monotonic links; MI catches U-shapes and works for categories |
| **4. Redundancy check** | For numeric pairs with \|rank correlation\| > 0.8, keep the **higher-IV** feature | Duplicate information | Correlated features split importance, unsettle logistic coefficients and confuse explanations |
| **5. Business sense check** | Remove `business_exclude`, re-add `business_force_include` | Features the business can't or shouldn't use | Fair lending and policy. Credit card behaviour is kept for review |

#### Step 2 in detail: WOE and IV
1. **Binning.** Numeric features are split into deciles, using training-row quantiles. Categories under 1% share are grouped as *Other*. **Missing values get their own bin**, because whether a value is missing often predicts default.
2. **WOE per bin:**

   `WOE = ln( %good in bin / %bad in bin )`

   A positive WOE means the bin is safer than average; a negative WOE means riskier. A smoothing of 0.5 is added to every count so empty bins don't produce infinity.
3. **IV:**

   `IV = Σ (%good − %bad) × WOE`

4. **WOE trend.** Each numeric feature is labelled *Monotonic* or *Not monotonic (review)*. A non-monotonic WOE isn't a reason to drop the feature, because tree models handle U-shapes. It is a prompt to look at the chart and check that the pattern makes business sense.

#### Step 3 in detail
- **Spearman** correlation with `TARGET` on ranks. It is robust to outliers and skew, and it measures monotonic relationships.
- **Mutual information**, computed from the same bins as the WOE. It measures *any* dependence, so a U-shaped age effect is kept even if Spearman is near zero. It is the only measure of the two that works for categories.
- A feature survives if **either** measure shows signal.

#### Step 4 in detail
- Rank (Spearman) correlation between surviving numeric features, on a training sample.
- For each pair above 0.8, starting with the most correlated, the **lower-IV feature is dropped**.
- On an exact IV tie, the readable version is kept: `AGE_YEARS` over `DAYS_BIRTH`, and `YEARS_EMPLOYED` over `DAYS_EMPLOYED`.
- Every decision is logged in the *redundancy decisions* table (kept, dropped, correlation, both IVs).

#### Step 5 in detail
- **`business_exclude`** (default `CODE_GENDER`): protected attributes should not drive credit decisions under fair-lending rules. Edit the list for your policy.
- **`business_force_include`** (default `CC_AVG_UTILIZATION`, `CC_MAX_DPD`): credit card behaviour is kept for business review even if a statistical step dropped it, as long as it passed the quality filter.
- The report records every feature, the step that dropped it and the reason. The **"Numbers for the slide"** line gives the count after each step.

### 7. Preprocessing per model

| | Logistic regression | XGBoost | CatBoost |
|---|---|---|---|
| Outliers | Clip at the training 1st/99th percentile | Not needed (splits are rank-based) | Not needed |
| Skew | `log1p` on non-negative columns with skew > 2 | Not needed | Not needed |
| Missing numbers | Median fill **plus a missing-indicator column** | Learned split direction | Learned |
| Scaling | **MinMaxScaler → [0, 1]** | Not needed | Not needed |
| Categories | Fill with "Missing", then **one-hot encode** (rare levels grouped) | Native categorical splits | Native (ordered target statistics) |

**Why clip before MinMax:** MinMax scaling uses the minimum and maximum. One very large income would squeeze everyone else into 0.00–0.01. Clipping and the log transform keep the scaled values spread out.

**No leakage:** for logistic regression, all of these steps are inside one sklearn `Pipeline`. Clip limits, medians and min/max are therefore re-fitted inside each CV fold, on that fold's training part only.

### 8. Hyperparameter tuning with cross-validation
- **`RandomizedSearchCV`** with **stratified 5-fold CV** on the training set, scored by **ROC AUC**. Each fold keeps the roughly 8% default rate.
- 12 random candidates per model by default. The search runs on a stratified sample of up to 60,000 training rows for speed.
- The best parameters are then **refitted on the full training set**.

| Model | Search space |
|---|---|
| Logistic regression | `C` from 0.001 to 10 (log scale); lower means stronger L2 regularization |
| XGBoost | trees 200–800, learning rate 0.02–0.15, depth 3–7, min child weight 1–60, row/column sampling, L2 `reg_lambda`, `gamma` |
| CatBoost | iterations 300–900, learning rate 0.02–0.15, depth 4–8, `l2_leaf_reg`, `random_strength`, `bagging_temperature` |

CatBoost is wrapped in a small sklearn-compatible class (`CatBoostSK`), because current scikit-learn cannot copy a CatBoost model that has category features, which the search needs to do.

### 9. Final fit and evaluation (test set)

| Metric | Meaning |
|---|---|
| **AUC / Gini** | Ranking power. Gini = 2·AUC − 1; credit teams usually quote Gini |
| **KS** | The maximum separation between the score distributions of defaulters and non-defaulters |
| **PR-AUC** | Precision-recall; more informative than AUC when defaults are rare |
| **Brier / log loss** | Whether the predicted probabilities are accurate (calibration) |
| **Overfit gap** | Train AUC − test AUC. Above about 0.05 suggests overfitting |

These outputs are also produced:
- **Gains table:** deciles from riskiest to safest, with default rate, cumulative share of defaults caught and lift.
- **Calibration curve:** predicted vs actual default rate by decile.
- **Decision threshold:** "decline the riskiest X%", showing the defaults caught, good applicants declined and the default rate among approved applicants.

### 10. Explainability
- **SHAP for all three models, in log-odds:**
  - XGBoost uses TreeSHAP (`pred_contribs`).
  - CatBoost uses its built-in `ShapValues`.
  - Logistic regression uses exact linear SHAP, `coef × (x − mean x)`, with one-hot and missing-indicator columns added back to their original feature.

  For every applicant, base value + SHAP values = the model's predicted log-odds. This was verified to within 1e-5.
- **Views:** global importance (mean |SHAP|), a beeswarm-style summary, a single-applicant waterfall, and partial dependence for any feature.
- **Logistic regression coefficients** are on 0–1 scaled inputs, so each coefficient is the change in log-odds from the lowest to the highest clipped value.

### 11. Outputs (`outputs/`)

| File | Contents |
|---|---|
| `pipeline_result.joblib` | Everything, including fitted models. Reload with `load_result()` |
| `feature_selection_report.csv` | Every candidate: IV, WOE trend, Spearman, MI, missing %, step dropped and reason |
| `feature_dictionary.csv` | Source table, join key, SQL and definition for each engineered feature |
| `model_comparison.csv` | CV AUC ± standard deviation, train/test metrics, overfit gap, best parameters |
| `cv_results.csv` | Every candidate from every search |
| `test_predictions.csv` | Applicant ID, TARGET and each model's probability |
| `shap_importance.csv` | Mean \|SHAP\| for each feature, for each model |
| `lr_coefficients.csv` | Logistic regression coefficients and odds ratios |

### 12–13. Plots and Streamlit view
`render_dashboard(result)` shows eight tabs:
1. **Data:** profile
2. **Feature engineering:** joins and dictionary
3. **Exploration**
4. **Feature selection:** funnel, IV chart, WOE chart, redundancy decisions, correlation heatmap and full report
5. **Train and tune:** CV fold scores, best parameters, the full search table and coefficients
6. **Test and compare:** ROC, defaults caught, calibration and gains
7. **SHAP:** importance, summary, waterfall and partial dependence
8. **Decision threshold**

Every figure function (`fig_roc`, `fig_woe`, `fig_shap_bar`, ...) returns a Plotly figure, so you can use them in your own pages.
