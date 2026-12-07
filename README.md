# Tata Play Subscriber Retention & Support Copilot

## 1. Overview

The Tata Play Subscriber Retention & Support Copilot is a data-driven project designed to analyse subscriber behaviour, understand customer churn, identify revenue risks, and support customer service operations.

The project uses Python, Pandas, NumPy, SQLite, and SQL to process subscriber and recharge data. It aims to develop insights that can help improve subscriber retention and customer support.

## 2. Reproduce

Follow these steps to set up and run the project.

### Step 1: Clone or download the project

Open the project folder in Visual Studio Code.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Generate the raw datasets

```bash
python generate_data.py
```

Expected generator output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Step 6: Audit the raw datasets

```bash
python src/audit_data.py
```

### Step 7: Clean and preprocess the datasets

```bash
python src/clean_data.py
```

### Step 8: Create the SQLite database

```bash
python src/database.py
```

### Step 9: Execute the SQL queries

```bash
python src/run_queries.py
```

## 3. Part A – Data Foundation

### Data Auditing

The raw datasets were examined to identify:

- Missing values
- Duplicate records
- Invalid values
- Inconsistent city names
- Inconsistent auto-renew spellings
- Invalid recharge amounts
- Orphan recharge records

Raw dataset details:

| Dataset | Raw Records |
|---|---:|
| Subscribers | 2,415 |
| Recharges | 13,055 |

### Data Cleaning

The following cleaning operations were performed:

- Removed 15 duplicate subscriber records.
- Removed 60 duplicate recharge records.
- Removed 10 orphan recharge records.
- Standardised city names.
- Standardised auto-renew values.
- Converted invalid recharge amounts into numeric values.
- Rebuilt 364 invalid recharge amounts using subscriber monthly recharge information.
- Standardised recharge status values.
- Preserved missing age and payment-mode values instead of inventing replacements.

### Clean Dataset Summary

| Dataset | Clean Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

Subscriber churn summary:

- Churned subscribers: 514
- Overall churn rate: 21.42%

Recharge status summary:

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

### SQLite Database

A SQLite database named `tataplay.db` was created at:

`data/tataplay.db`

It contains three tables:

1. `subscribers`
2. `recharges`
3. `plans`

### SQL Analysis

Four SQL queries were implemented:

**Q1 – Revenue by Plan**

Calculated total revenue, average recharge amount, and unique subscribers for each plan.

**Q2 – Subscribers Who Never Successfully Recharged**

Used a LEFT JOIN to identify subscribers without any successful recharge.

**Q3 – Customer Ranking Within Each City**

Used `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()` window functions to rank subscribers by successful recharge spending within each city.

**Q4 – Running Recharge Total**

Used a window function to calculate the running successful recharge total for subscriber `TP00010`.

The four SQL queries executed successfully.


## 4. Part B – Churn Prediction

### Dataset Analysis

The cleaned subscriber dataset contains 2,400 records and 17 columns.

The target variable is `churned`:

| Churn Status | Subscribers | Percentage |
|---|---:|---:|
| Not Churned (0) | 1,886 | 78.58% |
| Churned (1) | 514 | 21.42% |

### Data Preparation

- Identified missing values in age, payment_mode, and next_cycle_recharge_inr.
- Used median imputation for numeric features.
- Used most-frequent imputation for categorical features.
- Applied StandardScaler to numeric features.
- Applied OneHotEncoder to categorical features.
- Excluded subscriber_id because it is an identifier.
- Excluded next_cycle_recharge_inr and closure_request_logged to reduce data leakage risk.
- Used an 80:20 stratified train-test split.

### Model Development

A Logistic Regression classifier was developed using a Scikit-learn pipeline.

The model was trained on 1,920 records and evaluated on 480 records.

### Model Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 74.38% |
| Precision | 44.57% |
| Recall | 79.61% |
| F1 Score | 57.14% |

### Confusion Matrix

| | Predicted Not Churned | Predicted Churned |
|---|---:|---:|
| Actual Not Churned | 275 | 102 |
| Actual Churned | 21 | 82 |

### Saved Outputs
- Baseline script: `src/baseline_churn.py`
- Comparison script: `src/compare_models.py`
- Validation script: `src/validate_churn.py`
- Feature analysis script: `src/feature_importance.py`
- Model comparison: `reports/model_comparison.csv`
- Cross-validation report: `reports/churn_cross_validation.csv`
- Feature importance report: `reports/feature_importance.csv`

### Findings

The model achieved 79.61% recall for churned subscribers. It identified 82 of the 103 actual churners in the test set.

The precision of 44.57% indicates that many subscribers flagged as potential churners did not actually churn. Further model tuning and evaluation are required before real-world use.


### Baseline Model Comparison

A DummyClassifier using the most frequent class was implemented as a baseline.

| Metric | Baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 78.54% | 74.38% |
| Precision | 0.00% | 44.57% |
| Recall | 0.00% | 79.61% |
| F1 Score | 0.00% | 57.14% |

Although the baseline achieved higher accuracy, it failed to identify any churned subscribers. Logistic Regression provided more useful churn detection.

Comparison report: `reports/model_comparison.csv`

### Cross-Validation

Five-fold stratified cross-validation was performed on the training dataset.

| Metric | Mean Score | Standard Deviation |
|---|---:|---:|
| Accuracy | 74.74% | 1.83% |
| Precision | 44.62% | 2.51% |
| Recall | 73.49% | 2.97% |
| F1 Score | 55.50% | 2.52% |

Cross-validation report: `reports/churn_cross_validation.csv`

### Feature Importance

Logistic Regression coefficients were analysed to understand the features associated with churn predictions.

| Feature | Coefficient |
|---|---:|
| Support calls (90 days) | +1.1135 |
| Auto-renew: Yes | -0.8629 |
| Tenure (months) | -0.6072 |
| Auto-renew: No | +0.5911 |
| City: Kolkata | -0.4886 |

Positive coefficients indicate higher predicted churn, while negative coefficients indicate lower predicted churn, holding other model inputs constant.

Feature importance report: `reports/feature_importance.csv`

## 5. Part C – Customer Segmentation and Revenue at Risk


### 5.1 K-means Clustering

K-means clustering was performed on all 2,400 cleaned subscribers using three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardised using `StandardScaler`. K-means was evaluated for K values from 2 to 8 using `n_init=10` and `random_state=42`.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.2189 | 0.4199 |
| 3 | 2812.9584 | 0.3464 |
| 4 | 2193.9332 | 0.3400 |
| 5 | 1781.0921 | 0.3434 |
| 6 | 1502.4758 | 0.3440 |
| 7 | 1292.8304 | 0.3638 |
| 8 | 1191.4169 | 0.3355 |

**Final selection: K = 4**

K=4 was selected by considering the elbow curve, silhouette scores and business interpretability. K=2 has the highest silhouette score, but produces only two broad customer groups. K=8 has lower inertia because increasing the number of clusters reduces within-cluster distances, but lower inertia alone does not guarantee better or more useful segments.

### 5.2 Segment Profiles and Business Interpretation

The churn label was used only to describe the resulting clusters and was not used to build them.

| Segment ID | Subscribers | Mean Tenure (Months) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

**Business segment names and recommended actions**

| Segment | Business Name | Recommended Action |
|---|---|---|
| 0 | Budget Casual Viewers | Offer affordable recharge plans and relevant content packs. |
| 1 | Loyal Regular Viewers | Encourage auto-renewal and reward long-term loyalty. |
| 2 | Premium – High-Value Viewers | Provide premium support, exclusive offers and add-on recommendations. |
| 3 | At-Risk – Newer Subscribers | Prioritise retention calls, onboarding support and targeted recharge offers. |

Segment 2 is marked Premium because it has the highest average monthly recharge. Segment 3 is marked At-Risk because it has the highest churn rate.

Cluster numbers are only identifiers and do not represent an inherent ranking or order.

**New subscriber assignment**

A new subscriber with 4 months of tenure, 15 weekly viewing hours and INR 520 monthly recharge was assigned manually.

| Segment | Euclidean Distance |
|---:|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest centroid is Segment 3 (At-Risk – Newer Subscribers), with a distance of 0.1529. The second-nearest distance is 1.7083. The manual nearest-centroid calculation agrees with `kmeans.predict`, which also returns Segment 3.

The segment assignments are saved in `outputs/segments.csv`.

### 5.3 Correlation and Multicollinearity Analysis

The correlation matrix was calculated for five viewing-related features.

| Feature | Hours Watched | HD Hours | Sports Hours | Channels Watched |
|---|---:|---:|---:|---:|
| Hours Watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD Hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports Hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels Watched | 0.938 | 0.921 | 0.891 | 1.000 |

The following feature pairs have an absolute correlation greater than 0.9:

- Hours watched and HD hours: 0.979
- Hours watched and sports hours: 0.947
- Hours watched and channels watched: 0.938
- HD hours and sports hours: 0.927
- HD hours and channels watched: 0.921

These strong positive correlations indicate multicollinearity, where multiple features contain overlapping information.

### 5.4 Spend Prediction Models

Only subscribers with `churned = 0` were used to train the spend prediction models.

The target variable was `next_cycle_recharge_inr`, and the seven input features were:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

The data was split using `train_test_split(test_size=0.2, random_state=42)`, resulting in 1,508 training records and 378 testing records.

Each model used a `StandardScaler` followed by the regression estimator. Ridge and Lasso alpha values were selected using five-fold GridSearchCV with R² scoring.

| Model | Best Alpha | Cross-Validated R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.9930 | 20.1567 | 24.7015 |
| Ridge Regression | 0.01 | 0.9941 | 0.9930 | 20.1564 | 24.7010 |
| Lasso Regression | 0.1 | 0.9941 | 0.9930 | 20.1135 | 24.6488 |

All three models achieved approximately 0.993 test R², indicating strong predictive performance on the test dataset.

### 5.5 Lasso Feature Selection

Lasso Regression reduced the following coefficients to exactly zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

Lasso uses an L1 penalty that can shrink coefficients to zero. When features are strongly correlated and contain overlapping information, Lasso may retain some features while removing others. Therefore, a removed feature is not necessarily unimportant on its own.

### 5.6 Coefficient Stability Experiment

Five random 80% subsamples of the training dataset were used to compare Linear Regression and Ridge Regression with alpha = 30.

The population standard deviation (`np.std`, `ddof=0`) of the standardised `hours_watched_per_week` coefficient was calculated across the five fits.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha = 30) | 0.8955 |

Ridge Regression produced a substantially smaller coefficient standard deviation. This indicates that Ridge coefficients are less sensitive to changes in the training sample. With highly correlated features, individual Linear Regression coefficients may be unstable, so they should be interpreted cautiously.

### 5.7 Revenue at Risk

The Part B Logistic Regression model generated churn probabilities for all 480 test subscribers. The best Ridge spend model predicted next-cycle recharge amounts for all 480 subscribers, including those who had churned.

Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The 15 subscribers with the highest revenue at risk were saved in `outputs/retention_priority.csv`.

**Results:**

| Measure | Result |
|---|---:|
| Priority subscribers selected | 15 |
| Total revenue at risk | INR 13,081.31 |
| Subscribers who actually churned | 10 |
| Churned share of priority list | 66.67% |

The priority list meets the acceptance requirement of at least 9 actual churners among the top 15 subscribers.

**Evaluation limitation:** This list is built from test-set subscribers whose outcomes are already known, so it illustrates the revenue-at-risk method and is not a forward-looking evaluation.

### 5.8 Saved Outputs

- K-means analysis: `src/cluster_segments.py`
- Segment profiling and assignment: `src/profile_segments.py`
- K-means metrics: `reports/kmeans_metrics.csv`
- Elbow graph: `reports/kmeans_elbow.png`
- Segment assignments: `outputs/segments.csv`
- Correlation and spend analysis: `src/spend_analysis.py`
- Spend model comparison: `reports/spend_model_results.csv`
- Lasso coefficients: `reports/lasso_coefficients.csv`
- Coefficient stability: `reports/coefficient_stability.csv`
- Best Ridge model: `models/best_ridge_model.pkl`
- Test churn probabilities: `outputs/test_scores.csv`
- Retention priority list: `outputs/retention_priority.csv`
- Revenue-at-risk analysis: `src/revenue_at_risk.py`
## 6. Part D – Support Copilot

### 6.1 LLM Client and Retry Handling

Implemented a reusable LLM client in `src/llm_client.py` to communicate with the supplied mock LLM and optionally support a live OpenRouter endpoint.

The client supports:
- Bearer token authentication and JSON request headers.
- Model configuration using `openai/gpt-4o-mini`.
- Configurable temperature and maximum token limits.
- Automatic retries for HTTP 429 rate-limit responses.
- Exponential backoff using a base delay of 0.05 seconds.
- Clear error handling for HTTP 400, 401 and 404 responses.
- A warning when the response is truncated because of the token limit.

**Testing results**

| Test | Result |
|---|---|
| Missing authentication | HTTP 401 handled |
| Incorrect endpoint | HTTP 404 handled |
| Three-token response limit | Truncation warning verified |
| 30 logical requests | Successfully completed |
| Recovered rate limits | 3 |
| Total POST attempts | 33 |

The client also supports conversation-context testing and verifies that responses can depend on previously supplied messages.

Live mode reads the API key from the `OPENROUTER_API_KEY` environment variable. API credentials are not hardcoded in the project.

Script: `src/llm_client.py`

Test script: `src/test_llm_client.py`

The default project workflow uses the supplied deterministic mock LLM. No live API calls are required for grading.

### 6.2 Ticket Classification

Implemented ticket classification using LangChain's `ChatPromptTemplate`, a custom Python model function, and `StrOutputParser`.

Evaluated 146 readable support tickets using three prompting strategies:

| Metric | Weak Prompt | Zero-Shot | Few-Shot |
|---|---:|---:|---:|
| Valid labels | 0/146 | 146/146 | 146/146 |
| Correct predictions | 0 | 123 | 142 |
| Accuracy | 0% | 84.25% | 97.26% |

The weak prompt did not enforce the required label format. The zero-shot prompt achieved 84.25% accuracy, while adding 13 labelled examples improved accuracy to 97.26%.

The four incorrect few-shot predictions involved tickets containing competing intents, particularly cancellation language alongside signal or plan-related issues. A better prompt should prioritize the customer's main requested action and distinguish an actual cancellation request from a cancellation explicitly rejected by the customer.

Rate-limit handling was also verified: 18 rate limits were successfully recovered during each 146-ticket zero-shot and few-shot run.

Output: `outputs/ticket_classification.csv`

**Prompting and reasoning:** A concise explanation of the classification criteria can help when auditing ambiguous tickets. Full chain-of-thought output is unnecessary for routine classification because it increases response length without being required to produce or validate the category.
### 6.3 Structured Ticket Extraction

Implemented structured ticket extraction using Pydantic, LangChain's `PydanticOutputParser`, and the custom LLM client.

Each ticket is processed to extract:
- Subscriber ID (optional)
- Category (`billing`, `signal`, `plan_change`, `cancellation`, or `other`)
- Urgency (integer from 1 to 5)
- Refund request (`true` or `false`)

Pydantic validation checks the extracted fields, and invalid responses are retried up to two times. Tickets that still fail validation are marked for manual review.

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Total model attempts | 186 |

The extraction process successfully produced validated records for 146 tickets. The remaining four were retained for manual review rather than being treated as reliable results.

Output: `outputs/ticket_extraction.jsonl`

In a production support workflow, manual-review records should be routed to a human support agent.
### 6.4 Retrieval-Augmented Generation (RAG)

Implemented a policy retrieval pipeline using ChromaDB and TF-IDF vectorisation.

Five policy files were processed using 400-character chunks with 60-character overlap, producing 13 chunks.

The chunks were stored in an in-memory ChromaDB collection configured with cosine distance. A test query successfully retrieved three relevant chunks, with `retention_offers_policy.txt` appearing in the results.

**Implementation limitation:** The intended ONNX MiniLM embedding function could not run because of a Windows DLL loading error. TF-IDF vectorisation was used as a fallback. This provides keyword-based retrieval rather than the intended semantic retrieval, so the implementation requires further improvement.

Script: `src/rag_system.py`
### 6.5 Retention Copilot

Implemented a retention recommendation workflow that combines subscriber information from SQLite, churn probabilities from the Part B model, customer segments from Part C, and policy context retrieved through the RAG pipeline.

The workflow processes the 15 highest-priority subscribers from `outputs/retention_priority.csv`.

For each subscriber, it:
- Retrieves tenure and successful/failed recharge counts for the six-month period ending 31 March 2026.
- Reuses the existing Logistic Regression churn model and verifies that the recalculated probability matches the priority-list probability to four decimal places.
- Assigns a risk band: High (at least 0.40), Medium (at least 0.20), or Low.
- Retrieves three relevant policy chunks.
- Generates a structured retention recommendation.
- Validates the subscriber ID, risk band and policy source using Pydantic.

**Results**

| Metric | Result |
|---|---:|
| Subscribers processed | 15 |
| Validated briefs | 15 |
| High risk | 15 |
| Medium risk | 0 |
| Low risk | 0 |

**Recommended actions**

| Recommendation | Count |
|---|---:|
| 15% loyalty discount on next three recharges | 8 |
| Free add-on pack for two months | 5 |
| Auto-renew setup call and seven-day grace extension | 2 |
| No offer | 0 |

All 15 validated briefs cited `retention_offers_policy.txt`.

Output: `outputs/retention_briefs.jsonl`

The results reflect the existing Logistic Regression model and selected priority subscribers. The workflow uses a mock LLM and a TF-IDF retrieval fallback, so real-world recommendations require further testing.
## 7. Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** Subscriber, recharge and support ticket data are generated synthetic datasets and may not fully represent real customer behaviour.

2. **Churn prediction:** The Logistic Regression model produces false-positive predictions. Additional tuning and evaluation on real-world data are needed.

3. **Mock LLM:** The project uses a deterministic mock LLM rather than a live production language model.

4. **RAG retrieval:** The intended ONNX MiniLM embedding function could not run because of a Windows DLL loading error. TF-IDF vectorisation was used as a fallback, providing keyword-based retrieval rather than semantic retrieval.

5. **Incomplete RAG evaluation:** The initial policy indexing and retrieval test succeeded, but the complete 16-question evaluation and grounded-versus-ungrounded answer comparison have not been completed.

6. **Revenue at risk:** The retention priority list was evaluated using test-set subscribers whose actual outcomes are already known. It is not a forward-looking production evaluation.

7. **Retention recommendations:** Generated recommendations require human review before being communicated to customers.

### Next Steps

- Replace synthetic data with approved real-world subscriber data.
- Improve churn prediction through further model tuning and monitoring.
- Implement semantic embeddings for policy retrieval.
- Complete the 16-question RAG evaluation.
- Test with a live LLM through secure environment-based API credentials.
- Introduce human approval and monitoring into the retention workflow.
