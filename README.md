# Tata Play Subscriber Retention & Support Copilot

## Overview

This project focuses on analysing Tata Play subscriber data to understand customer behaviour, identify subscribers who may leave the service, and support customer retention.

The project uses Python, Pandas, NumPy, SQL, Machine Learning and Retrieval-Augmented Generation (RAG).

The project is divided into four parts:

- Part A – Data Foundation:** Audit, clean, store and query subscriber data.
- Part B – Churn Prediction:** Build a machine learning model to predict subscriber churn.
- Part C – Customer Segmentation:** Group subscribers and analyse revenue at risk.
- Part D – Support Copilot:** Classify support tickets, extract information and answer policy questions.
## Reproduce

Run the following commands in Windows PowerShell from the project folder.

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

2. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the required libraries:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Generate the raw project data:

   ```powershell
   python generate_data.py
   ```

5. Clean the subscriber and recharge data:

   ```powershell
   python clean_data.py
   ```

6. Create the SQLite database:

   ```powershell
   python create_database.py
   ```

7. Run the SQL queries:

   ```powershell
   python run_queries.py
   ```
   ## Part A – Data Foundation

### 1. Raw Data Audit

The project contains subscriber and recharge data.

| Audit item | Subscribers | Recharges |
|---|---:|---:|
| Original rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Invalid or missing values | 99 blank ages; 6 ages outside 10–100; 116 blank payment modes; 516 blank next-cycle recharge amounts | 366 non-numeric amounts; 10 invalid subscriber IDs |
| Distinct city spellings | 22 | — |
| Distinct auto-renew spellings | 6 | — |
| Distinct status spellings | — | 6 |

### 2. Subscriber Data Cleaning

The following cleaning operations were performed:

- Removed 15 exact duplicate rows.
- Standardised city names into seven cities.
- Standardised `auto_renew` values to `Yes` and `No`.
- Converted ages outside the 10–100 range into missing values.
- Did not fill missing values.

**Final subscriber results**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

| Item | Final result |
|---|---:|
| Total subscribers | 2,400 |
| Auto-renew No | 1,355 |
| Auto-renew Yes | 1,045 |
| Missing age | 104 |
| Missing payment mode | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

### 3. Recharge Data Cleaning

The following cleaning operations were performed:

- Removed 60 exact duplicate rows.
- Removed 10 rows with invalid subscriber IDs.
- Converted recharge status values to lowercase.
- Converted recharge amounts into numeric values.
- Rebuilt 364 non-numeric recharge amounts using the subscriber's `monthly_recharge_inr`.
- Converted `recharge_date` into a date format.

**Final recharge results**

| Item | Final result |
|---|---:|
| Final recharge rows | 12,985 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Amounts rebuilt | 364 |
| Total successful recharge amount | ₹64,57,573 |

The `plans.csv` file was copied unchanged into `data/clean/`.

**Missing-value handling:** No missing values were filled in Part A. Missing values were kept because imputation belongs inside the Part B machine learning pipeline, after the train-test split, to prevent information leakage.

### 4. SQLite Database

The cleaned subscriber, recharge and plan tables were stored in `data/tataplay.db` using SQLite and Pandas `to_sql()`.

The database contains three tables:

- `subscribers`
- `recharges`
- `plans`

### 5. SQL Query Results

**Q1 – Revenue by plan**

| Plan | Total revenue (INR) | Average revenue (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 – Subscribers who never successfully recharged**

- Total subscribers: 76
- Subscribers with zero tenure: 68

An INNER JOIN would hide these 76 subscribers because they have no matching successful recharge record. A LEFT JOIN keeps all subscribers, including those without a successful recharge.

**Q3 – Ranking within each city**

| City | Subscribers with RANK() = 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber ID | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` is suitable for finding all top spenders, including ties. `DENSE_RANK()` also includes ties but numbers the following ranks differently, while `ROW_NUMBER()` gives every subscriber a unique number and would exclude tied top spenders if we selected only row number 1.

**Q4 – Running total for TP00010**

| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B – Churn Prediction
# Data leakage experiment

The following columns were excluded from model features because they are not available at prediction time:

- 'closure_request_logged'
- 'next_cycle_recharge_inr'

| Model | Validation Accuracy | Churn F1 |
|---|---:|---:|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

The model with leakage achieved very high scores because it used information that would only be known at or after the cancellation event. This information is not available when the retention team needs to make an early prediction, so these columns must not be used in the final model.

### Preprocessing results

A ColumnTransformer was used for numeric and categorical features. It was fitted only on training data.

| Check | Result |
|---|---:|
| Transformed training columns | 31 |
| Transformed validation columns | 31 |
| Missing values after transformation | 0 |
| Learned median age | 38.0 |
| Training tenure mean | 22.65 |
| Full-data tenure mean | 22.46 |

The means differ because the scaler was fitted only on training data, not on all subscribers.

### Baseline and model results

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | — | 0.785 | — | — | 0.000 |
| Logistic Regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | — | — | — | Approximately 0.46 |
| Random Forest | 1.000 | — | — | — | 0.514 |

### Decision Tree depth experiment

| Max depth | Training accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The best validation F1 was 0.545 at depth 6. The widening gap between training accuracy and validation performance indicates overfitting. A greedy decision tree repeatedly chooses locally useful splits, which can fit noise and specific training examples.
### GridSearchCV – Hyperparameter Tuning

Used 5-fold StratifiedKFold cross-validation with F1 scoring. GridSearchCV was fitted using training data only.

**Logistic Regression**

| Metric | Result |
|---|---:|
| Best C | 100 |
| Mean CV F1 | 0.5073 |
| Standard deviation | 0.0352 |

**Random Forest**

| Parameter | Best value |
|---|---:|
| max_depth | 8 |
| max_features | 5 |
| n_estimators | 100 |
| Mean CV F1 | 0.4385 |
| Standard deviation | 0.0614 |

Random Forest tested 45 parameter combinations with 5-fold cross-validation, resulting in 225 model fits.

### Business Cost and Threshold Selection

Business costs:
- Missing a churner (False Negative): ₹1,200.
- Giving an unnecessary offer (False Positive): ₹300.

Thresholds were selected using validation data.

| Model | Selected threshold | Validation cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

Random Forest was selected because it had the lower validation cost.

### Final Test Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| TN | 275 | 310 |
| FP | 102 | 67 |
| FN | 17 | 29 |
| TP | 86 | 74 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 | 0.591 | 0.607 |
| Test business cost | ₹51,000 | ₹54,900 |

Baseline test costs:
- No offers: ₹123,600.
- Offer everyone: ₹113,100.

Random Forest was selected based on validation cost, not test cost. Logistic Regression had a lower test cost, but the test data was reserved for final evaluation.

### Feature Importance

Top five Random Forest features:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.1961 |
| recency_days | 0.0906 |
| tenure_months | 0.0818 |
| n_success_6m | 0.0786 |
| hd_hours_per_week | 0.0668 |

`support_calls_90d` was the most important feature.

### Logistic Regression Coefficients

| Feature | Coefficient |
|---|---:|
| support_calls_90d | +1.0747 |
| tenure_months | -0.5112 |
| n_failed_6m | +0.2111 |

Positive coefficients increase predicted churn likelihood, while negative coefficients decrease it, holding other features constant.

### Saved Model and Test Scores

Saved the selected Random Forest pipeline using Joblib.

Files created:
- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

The saved model was reloaded successfully, and its test predictions matched the original predictions exactly.

The test score file contains 480 rows and three columns:
- `subscriber_id`
- `churn_probability`
- `churned`

No preprocessing, model fitting, or threshold selection was performed using test data.
## Part C – Customer Segmentation and Revenue at Risk

### 1. Customer Segmentation

Used K-Means clustering to group subscribers based on:
- Tenure months
- Hours watched per week
- Monthly recharge amount

StandardScaler was used before clustering. Tested K values from 2 to 8 and selected K=4 based on the elbow method and business interpretability.

### Segment Profiles

| Segment | Subscribers | Avg. Tenure | Avg. Weekly Hours | Avg. Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Budget Casual | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal Regular | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium Engaged | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| New At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Business interpretation:
- **Budget Casual:** Lower recharge and viewing activity; focus on affordable plans and engagement.
- **Loyal Regular:** Longer-tenure subscribers; focus on loyalty rewards.
- **Premium Engaged:** Highest recharge and viewing activity; focus on premium content and upgrades.
- **New At-Risk:** Lowest tenure and highest churn rate; focus on onboarding and early retention.

Saved subscriber segment assignments in `outputs/segments.csv`.

### 2. Spend Prediction

Built spend prediction models using non-churned subscribers and `next_cycle_recharge_inr` as the target.

Compared Linear Regression, Ridge and Lasso regression.

| Model | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.16 | 24.70 |
| Ridge | 0.993 | 20.16 | 24.70 |
| Lasso | 0.993 | 20.11 | 24.65 |

Ridge achieved a cross-validation R² of 0.9941. Lasso removed some less useful features by setting their coefficients to zero.

A coefficient stability experiment showed that Ridge had lower coefficient variation than Linear Regression.

### 3. Revenue at Risk

Combined churn probabilities from the test score file with predicted next-cycle recharge amounts.

Calculated revenue at risk using:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The top 15 subscribers were selected based on revenue at risk.

| Metric | Result |
|---|---:|
| Test subscribers analysed | 480 |
| Priority subscribers selected | 15 |
| Top 15 revenue at risk | ₹8,716.53 |
| Actually churned among top 15 | 12 |

Saved the priority list in `outputs/retention_priority.csv`.

This analysis helps the retention team prioritise subscribers who have both a high churn probability and higher expected recharge value.
 ## Part D – Support Copilot

### Overview

Part D builds an offline Support Copilot for Tata Play. It uses a mock LLM, structured output validation, policy retrieval, and subscriber information to support customer service and retention decisions.

### Task 1 – Reliable LLM Client

Created `llm_client.py` with a reusable `call_llm()` function.

Key features:
- Supports offline mock LLM by default.
- Supports optional live mode using environment variables.
- Handles HTTP errors clearly.
- Retries HTTP 429 rate-limit errors using exponential backoff.
- Warns when the response is incomplete because of token limits.

Tested successful responses, authentication errors, invalid URLs, retry behaviour, and conversation memory.

### Task 2 – Ticket Classification

Classified 146 readable support tickets into four categories.

| Method | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0 | 0 | 0% |
| Zero-shot prompt | 146 | 123 | 84.25% |
| Few-shot prompt | 146 | 142 | 97.26% |

Few-shot prompting improved classification accuracy by providing examples of the expected categories and output format.

Results saved in `outputs/ticket_classification.csv`.

### Task 3 – Structured Ticket Extraction

Used Pydantic to validate extracted ticket information.

Extracted fields:
- Subscriber ID
- Ticket category
- Urgency
- Refund request

Results:

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid records | 146 |
| Manual review | 4 |
| Successful first attempts | 118 |
| Successful after one retry | 28 |
| Required two retries | 4 |
| Total mock API calls | 209 |

Invalid records were retried up to two times. Records that still failed validation were marked for manual review.

Results saved in `outputs/ticket_extractions.jsonl`.

### Task 4 – RAG Policy Assistant

Built a Retrieval-Augmented Generation (RAG) system using ChromaDB and the ONNX MiniLM embedding model.

Implementation:
- Loaded five Tata Play policy documents.
- Split documents into chunks of 400 characters with 60-character overlap.
- Stored 13 chunks in an in-memory ChromaDB collection.
- Retrieved the top three relevant chunks for each question.
- Used a similarity threshold of 0.32.
- Returned a fallback response when the retrieved information was not sufficiently relevant.

Evaluation results:

| Metric | Result |
|---|---:|
| Total evaluation questions | 16 |
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Correct top-1 retrievals | 12/12 |
| Correct top-3 retrievals | 12/12 |
| Correct grounded answers | 12/12 |
| Correct unanswerable fallbacks | 4/4 |
| Keyword baseline accuracy | 9/12 |

The smaller chunk experiment (200 characters with 30-character overlap) produced 25 chunks and lower retrieval and answer quality. Therefore, the original 400/60 configuration was retained.

Results saved in `outputs/rag_eval.csv`.

### Task 5 – Retention Copilot

Created `copilot.py` to generate retention briefs for the 15 highest-priority subscribers.

Implementation:
- Reused the shared feature-building functions from `features.py`.
- Loaded the trained churn model and verified that the re-scored probabilities matched the original predictions to four decimal places.
- Retrieved subscriber information and failed recharge counts from SQLite.
- Retrieved the top three policy chunks.
- Generated JSON retention briefs.
- Validated subscriber ID, risk band, recommended action, and policy source using Pydantic and additional validation rules.
- Retried invalid responses up to two times.

Retention rules:

| Condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and grace extension |
| High risk and at least 12 months tenure | Loyalty discount of 15% |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No offer |

Final results:

| Metric | Count |
|---|---:|
| Total subscribers | 15 |
| Valid briefs | 15 |
| Manual review | 0 |
| High risk | 14 |
| Medium risk | 1 |
| Low risk | 0 |

Recommended actions:

| Action | Count |
|---|---:|
| Free add-on pack for 2 months | 6 |
| Auto-renew setup call and grace extension | 4 |
| Loyalty discount 15% | 4 |
| No offer | 1 |

Results saved in `outputs/retention_briefs.jsonl`.

### Limitations

1. **Synthetic data:** The project uses generated subscriber, recharge, and ticket data. Real customer behaviour may be different.
2. **Limited prediction period:** Features and churn predictions use a fixed prediction date of March 31, 2026. Performance may change with different time periods.
3. **Mock LLM:** The default mock LLM is deterministic and does not represent the full behaviour of a production language model.
4. **Limited priority list:** The retention copilot processes only the 15 subscribers selected in the test priority list.
5. **RAG retrieval limitations:** Some unanswerable questions have relatively close similarity scores, so selecting a reliable threshold can be difficult.
6. **Limited policy documents:** The assistant can answer only from the five policy documents included in this project.

### Next Steps

- Test the system with real and larger customer datasets.
- Evaluate churn predictions using different time periods.
- Improve policy retrieval using better chunking and retrieval strategies.
- Test the copilot with a production LLM after proper validation and security checks.
- Integrate the system with a customer support dashboard.
- Monitor retention offer effectiveness and customer responses over time.

### Conclusion

This project demonstrates a complete subscriber retention workflow using data cleaning, churn prediction, customer segmentation, spend prediction, ticket classification, structured extraction, RAG, and retention brief generation.

The Support Copilot successfully generated and validated all 15 retention briefs without requiring manual review.