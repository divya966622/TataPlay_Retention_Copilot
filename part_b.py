import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import confusion_matrix
import numpy as np
import os
import joblib
from features import build_features, get_model_features



subscribers = pd.read_csv("data/clean/subscribers.csv")


recharges = pd.read_csv("data/clean/recharges.csv")

print("Subscriber shape:", subscribers.shape)


print("\nChurn counts:")
print(subscribers["churned"].value_counts())


print("\nChurn percentage:")
print(subscribers["churned"].value_counts(normalize=True) * 100)
print("\nRecharge columns:")
print(recharges.columns)

print("\nRecharge sample:")
print(recharges.head())

print("\nRecharge date range:")
print(recharges["recharge_date"].min())
print(recharges["recharge_date"].max())

# Convert recharge_date into datetime format
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Set prediction date
prediction_date = pd.Timestamp("2026-03-31")

# Calculate six-month starting date
start_date = prediction_date - pd.DateOffset(months=6)

# Select recharge records from the last six months
last_6_months = recharges[
    (recharges["recharge_date"] >= start_date) &
    (recharges["recharge_date"] <= prediction_date)
]

# Keep successful and failed recharges
success_recharges = last_6_months[
    last_6_months["status"] == "success"
]

failed_recharges = last_6_months[
    last_6_months["status"] == "failed"
]


success_count = success_recharges.groupby("subscriber_id").size()



failed_count = failed_recharges.groupby("subscriber_id").size()


last_success_date = success_recharges.groupby("subscriber_id")[
    "recharge_date"
].max()


subscribers["n_success_6m"] = (
    subscribers["subscriber_id"].map(success_count).fillna(0)
)

subscribers["n_failed_6m"] = (
    subscribers["subscriber_id"].map(failed_count).fillna(0)
)

subscribers["last_success_date"] = subscribers["subscriber_id"].map(
    last_success_date
)


subscribers["recency_days"] = (
    prediction_date - subscribers["last_success_date"]
).dt.days


print("\nRecharge features:")
print(subscribers[
    ["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
].head())

print("\nMissing recency values:")
print(subscribers["recency_days"].isna().sum())
print(subscribers[
    ["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
].head(10).to_string(index=False))

print("\nMissing recency values:")
print(subscribers["recency_days"].isna().sum())

print("\nMissing recharge counts:")
print(subscribers[["n_success_6m", "n_failed_6m"]].isna().sum())

from sklearn.model_selection import train_test_split

# Target column
y = subscribers["churned"]
X = get_model_features(subscribers)
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)
print("\nDataset split:")
print("Training:", X_train.shape, "Churners:", y_train.sum())
print("Validation:", X_val.shape, "Churners:", y_val.sum())
print("Test:", X_test.shape, "Churners:", y_test.sum())

# Leakage experiment
X_with_leakage = subscribers.drop(
    columns=["subscriber_id", "churned", "last_success_date"]
)

# Split the data using the same train-validation-test approach
X_rem_leak, X_test_leak, y_rem_leak, y_test_leak = train_test_split(
    X_with_leakage,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train_leak, X_val_leak, y_train_leak, y_val_leak = train_test_split(
    X_rem_leak,
    y_rem_leak,
    test_size=0.25,
    stratify=y_rem_leak,
    random_state=42
)

# Identify numeric and categorical columns
numeric_columns = X_with_leakage.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X_with_leakage.select_dtypes(
    include=["object"]
).columns.tolist()

# Create preprocessing steps
numeric_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_process, numeric_columns),
    ("categorical", categorical_process, categorical_columns)
])

# Create Random Forest pipeline
leakage_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train model with leakage columns
leakage_model.fit(X_train_leak, y_train_leak)

# Predict validation data
leakage_predictions = leakage_model.predict(X_val_leak)

print("\nWith leakage:")
print("Accuracy:", accuracy_score(y_val_leak, leakage_predictions))
print("F1 score:", f1_score(y_val_leak, leakage_predictions))

# Model without leakage columns

# Select only the permitted features
X_without_leakage = subscribers.drop(
    columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr",
        "last_success_date"
    ]
)

# Split into training, validation and test
X_rem_clean, X_test_clean, y_rem_clean, y_test_clean = train_test_split(
    X_without_leakage,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train_clean, X_val_clean, y_train_clean, y_val_clean = train_test_split(
    X_rem_clean,
    y_rem_clean,
    test_size=0.25,
    stratify=y_rem_clean,
    random_state=42
)


numeric_columns_clean = X_without_leakage.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns_clean = X_without_leakage.select_dtypes(
    include=["str"]
).columns.tolist()

# Preprocessing
preprocessor_clean = ColumnTransformer([
    ("numeric", numeric_process, numeric_columns_clean),
    ("categorical", categorical_process, categorical_columns_clean)
])

# Random Forest pipeline
clean_model = Pipeline([
    ("preprocessor", preprocessor_clean),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train without leakage
clean_model.fit(X_train_clean, y_train_clean)

# Predict validation data
clean_predictions = clean_model.predict(X_val_clean)

print("\nWithout leakage:")
print("Accuracy:", accuracy_score(y_val_clean, clean_predictions))
print("F1 score:", f1_score(y_val_clean, clean_predictions))


# Step 5: Preprocessing without leakage

# Numeric columns
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical columns
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Numeric preprocessing
numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing steps
preprocessor = ColumnTransformer([
    ("num", numeric_preprocessor, numeric_features),
    ("cat", categorical_preprocessor, categorical_features)
])

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation data
X_val_transformed = preprocessor.transform(X_val)

# Display results
print("\nPreprocessing results:")
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)

print(
    "Missing values after transformation:",
    pd.isna(X_train_transformed).sum()
)
# Get the numeric imputer
numeric_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]

# Get the scaler
scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

# Find age position in numeric features
age_index = numeric_features.index("age")

# Find tenure position
tenure_index = numeric_features.index("tenure_months")

print("\nLearned preprocessing statistics:")

print("Median age:", numeric_imputer.statistics_[age_index])

print("Training tenure mean:", scaler.mean_[tenure_index])

print("Full data tenure mean:", subscribers["tenure_months"].mean())
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score



baseline_predictions = [0] * len(y_val)

print("\nMajority Class Baseline:")
print("Accuracy:", accuracy_score(y_val, baseline_predictions))
print("Churn F1:", f1_score(y_val, baseline_predictions))


# Step 6B: Logistic Regression pipeline

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

# Train Logistic Regression
logistic_model.fit(X_train, y_train)

# Predict validation data
logistic_predictions = logistic_model.predict(X_val)

print("\nLogistic Regression:")
print("Accuracy:", accuracy_score(y_val, logistic_predictions))
print("Precision:", precision_score(y_val, logistic_predictions))
print("Recall:", recall_score(y_val, logistic_predictions))
print("F1:", f1_score(y_val, logistic_predictions))

from sklearn.tree import DecisionTreeClassifier

# Step 7: Decision Tree

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

print("\nDecision Tree:")
print("Training accuracy:", accuracy_score(y_train, tree_train_predictions))
print("Validation F1:", f1_score(y_val, tree_val_predictions))


# Step 7B: Random Forest

forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_val_predictions = forest_model.predict(X_val)

print("\nRandom Forest:")
print("Training accuracy:", accuracy_score(y_train, forest_train_predictions))
print("Validation F1:", f1_score(y_val, forest_val_predictions))

# Decision Tree depth experiment

print("\nDecision Tree Depth Results")

for depth in range(1, 11):

    # Create Decision Tree
    depth_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train model
    depth_model.fit(X_train, y_train)

    # Training predictions
    train_predictions = depth_model.predict(X_train)

    # Validation predictions
    val_predictions = depth_model.predict(X_val)

    # Calculate accuracy and F1
    train_accuracy = accuracy_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    print(
        "Depth:", depth,
        "Training Accuracy:", round(train_accuracy, 3),
        "Validation F1:", round(val_f1, 3)
    )



cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nCross-validation:")
print("Number of folds:", cv.get_n_splits())
# 6. Logistic Regression GridSearchCV

lr_grid_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    estimator=lr_grid_pipeline,
    param_grid=lr_param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("\nLogistic Regression GridSearch Results:")
print("Best parameters:", lr_grid.best_params_)
print("Best CV F1:", lr_grid.best_score_)

best_index = lr_grid.best_index_
print("CV F1 standard deviation:",
      lr_grid.cv_results_["std_test_score"][best_index])

# 7. Random Forest GridSearchCV

rf_grid_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_grid_pipeline,
    param_grid=rf_param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nRandom Forest GridSearch Results:")
print("Best parameters:", rf_grid.best_params_)
print("Best CV F1:", rf_grid.best_score_)

best_index = rf_grid.best_index_

print(
    "CV F1 standard deviation:",
    rf_grid.cv_results_["std_test_score"][best_index]
)
# 8. Threshold selection using validation data

lr_best_model = lr_grid.best_estimator_
rf_best_model = rf_grid.best_estimator_

lr_val_prob = lr_best_model.predict_proba(X_val)[:, 1]
rf_val_prob = rf_best_model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.05)


def find_best_threshold(probabilities, actual):
    best_cost = float("inf")
    best_threshold = 0

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual, predictions, labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    return best_threshold, best_cost


lr_threshold, lr_cost = find_best_threshold(lr_val_prob, y_val)
rf_threshold, rf_cost = find_best_threshold(rf_val_prob, y_val)

print("\nValidation Threshold Results:")
print("Logistic Regression threshold:", lr_threshold)
print("Logistic Regression cost:", lr_cost)

print("Random Forest threshold:", rf_threshold)
print("Random Forest cost:", rf_cost)
# 9. Final Test Set Evaluation

# Logistic Regression
lr_test_prob = lr_best_model.predict_proba(X_test)[:, 1]
lr_test_pred = (lr_test_prob >= lr_threshold).astype(int)

# Random Forest
rf_test_prob = rf_best_model.predict_proba(X_test)[:, 1]
rf_test_pred = (rf_test_prob >= rf_threshold).astype(int)


def evaluate_model(name, actual, predictions):
    tn, fp, fn, tp = confusion_matrix(
        actual, predictions, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    print("\n", name)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Precision:", precision_score(actual, predictions))
    print("Recall:", recall_score(actual, predictions))
    print("F1 Score:", f1_score(actual, predictions))
    print("Total Business Cost:", cost)


evaluate_model("Logistic Regression Test Results", y_test, lr_test_pred)

evaluate_model("Random Forest Test Results", y_test, rf_test_pred)

print("\nBaseline Costs:")
print("No offers:", 1200 * sum(y_test))
print("Offer everyone:", 300 * (len(y_test) - sum(y_test)))
# 10. Select Final Model

selected_model = rf_best_model
selected_threshold = rf_threshold

print("\nSelected Model: Random Forest")
print("Selected Threshold:", selected_threshold)
print("Validation Cost:", rf_cost)
# 11. Random Forest Feature Importance

feature_names = selected_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_values = selected_model.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 5 Important Features:")
print(importance_df.head(5))
# 12. Logistic Regression Coefficients

lr_feature_names = lr_best_model.named_steps[
    "preprocessor"
].get_feature_names_out()

lr_coefficients = lr_best_model.named_steps[
    "model"
].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

print("\nImportant Logistic Regression Coefficients:")

for feature in [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]:
    result = coefficient_df[
        coefficient_df["feature"] == feature
    ]
    print(result)
    # 13. Save Final Model

os.makedirs("outputs", exist_ok=True)

joblib.dump(selected_model, "outputs/churn_model.joblib")

print("\nModel saved successfully!")


# 14. Reload Model

loaded_model = joblib.load("outputs/churn_model.joblib")

loaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

loaded_predictions = (
    loaded_probabilities >= selected_threshold
).astype(int)

print(
    "Predictions match:",
    np.array_equal(rf_test_pred, loaded_predictions)
)


# 15. Create Test Scores CSV

test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": loaded_probabilities,
    "churned": y_test.values
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("Test scores saved successfully!")
print("Test score shape:", test_scores.shape)