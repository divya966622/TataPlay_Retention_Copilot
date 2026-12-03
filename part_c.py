
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load clean subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Subscriber shape:", subscribers.shape)

print("\nFirst five rows:")
print(subscribers.head())

print("\nMissing values:")
print(subscribers.isnull().sum())


# Step 1: Select exactly three features
cluster_features = subscribers[
    ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
]

# Step 2: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_features)

print("\nScaled data shape:", X_scaled.shape)
print("Feature means:", X_scaled.mean(axis=0))
print("Feature standard deviations:", X_scaled.std(axis=0))


# Step 3: Test K values from 2 to 8
results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })


# Step 4: Display results
results_df = pd.DataFrame(results)

print("\nK-means Results:")
print(results_df.round(3))

# Step 5: Final K-means model with K=4

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

# Step 6: Segment profile

segment_profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_hours=("hours_watched_per_week", "mean"),
    avg_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

segment_profile["churn_rate"] = segment_profile["churn_rate"] * 100

print("\nSegment Profile:")
print(segment_profile.round(2))
# Step 7: Assign business names

segment_names = {
    0: "Budget Casual",
    1: "Loyal Regular",
    2: "Premium Engaged",
    3: "New At-Risk"
}

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

print("\nSegment names assigned:")
print(subscribers[["subscriber_id", "segment_id", "segment_name"]].head())

# Step 8: Assign a new subscriber manually

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale using the existing fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate distance to each centroid
distances = []

for i, centroid in enumerate(kmeans.cluster_centers_):

    distance = np.linalg.norm(new_scaled[0] - centroid)

    distances.append({
        "segment_id": i,
        "segment_name": segment_names[i],
        "distance": distance
    })

distance_df = pd.DataFrame(distances)

print("\nDistances to each segment:")
print(distance_df.sort_values("distance").round(3))

# Find nearest segment manually
nearest_segment = distance_df.loc[
    distance_df["distance"].idxmin()
]

print("\nManual assignment:")
print(nearest_segment)

# Verify using KMeans predict
predicted_segment = kmeans.predict(new_scaled)[0]

print("\nKMeans predict segment:", predicted_segment)
print("KMeans predict name:", segment_names[predicted_segment])
# Step 9: Save segment results

import os

os.makedirs("outputs", exist_ok=True)

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nSegments file saved successfully!")
print("Total rows:", len(segments_output))
print("Columns:", list(segments_output.columns))



correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(3))


# Find pairs with absolute correlation above 0.9

print("\nHighly correlated feature pairs:")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                correlation_features[i],
                "and",
                correlation_features[j],
                ":",
                round(correlation, 3)
            )



# Select only subscribers who did not churn
not_churned = subscribers[subscribers["churned"] == 0].copy()

# Select seven input features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = not_churned[features]

# Target variable
y = not_churned["next_cycle_recharge_inr"]

print("\nSpend Model Data:")
print("Total rows:", len(not_churned))
print("Missing target values:", y.isnull().sum())

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Step 2: Linear Regression Pipeline

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Train the model
linear_pipeline.fit(X_train, y_train)

# Predict test values
linear_predictions = linear_pipeline.predict(X_test)

# Calculate evaluation metrics
linear_r2 = r2_score(y_test, linear_predictions)
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))

print("\nLinear Regression Results:")
print("R2 Score:", round(linear_r2, 4))
print("MAE:", round(linear_mae, 2))
print("RMSE:", round(linear_rmse, 2))

# Step 3: Ridge Regression with GridSearchCV

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

# Alpha values to test
alpha_values = {
    "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
}

# Grid Search
ridge_search = GridSearchCV(
    ridge_pipeline,
    alpha_values,
    cv=5,
    scoring="r2"
)

# Train using training data only
ridge_search.fit(X_train, y_train)

# Best model
best_ridge = ridge_search.best_estimator_

# Predictions
ridge_predictions = best_ridge.predict(X_test)

# Evaluation
ridge_r2 = r2_score(y_test, ridge_predictions)
ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))

print("\nRidge Regression Results:")
print("Best Alpha:", ridge_search.best_params_)
print("Cross Validation R2:", round(ridge_search.best_score_, 4))
print("Test R2:", round(ridge_r2, 4))
print("MAE:", round(ridge_mae, 2))
print("RMSE:", round(ridge_rmse, 2))
# Step 4: Lasso Regression with GridSearchCV

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Alpha values
alpha_values = {
    "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
}

# Grid Search
lasso_search = GridSearchCV(
    lasso_pipeline,
    alpha_values,
    cv=5,
    scoring="r2"
)

# Train model
lasso_search.fit(X_train, y_train)

# Best model
best_lasso = lasso_search.best_estimator_

# Predictions
lasso_predictions = best_lasso.predict(X_test)

# Evaluation
lasso_r2 = r2_score(y_test, lasso_predictions)
lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))

print("\nLasso Regression Results:")
print("Best Alpha:", lasso_search.best_params_)
print("Cross Validation R2:", round(lasso_search.best_score_, 4))
print("Test R2:", round(lasso_r2, 4))
print("MAE:", round(lasso_mae, 2))
print("RMSE:", round(lasso_rmse, 2))


# Step 5: Check Lasso coefficients

lasso_coefficients = best_lasso.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "Feature": features,
    "Coefficient": lasso_coefficients
})

print("\nLasso Coefficients:")
print(coefficient_table.round(6))

# Find exactly zero coefficients
zero_features = coefficient_table[
    coefficient_table["Coefficient"] == 0
]

print("\nFeatures with exactly zero coefficients:")
print(zero_features["Feature"].tolist())

# Step 6: Coefficient Stability Experiment

linear_hour_coefficients = []
ridge_hour_coefficients = []

for k in range(5):

    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(X_sample, y_sample)

    linear_hour_coefficients.append(
        linear_stability.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    # Ridge Regression
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(X_sample, y_sample)

    ridge_hour_coefficients.append(
        ridge_stability.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

# Calculate population standard deviation
linear_std = np.std(linear_hour_coefficients, ddof=0)
ridge_std = np.std(ridge_hour_coefficients, ddof=0)

print("\nCoefficient Stability Results:")
print("Linear coefficients:", linear_hour_coefficients)
print("Ridge coefficients:", ridge_hour_coefficients)

print("Linear Regression population std:", round(linear_std, 4))
print("Ridge population std:", round(ridge_std, 4))

# Task 4: Revenue at Risk

# Step 1: Load Part B test predictions
test_scores = pd.read_csv("outputs/test_scores.csv")

# Step 2: Merge predictions with subscriber data
test_subscribers = test_scores.merge(
    subscribers,
    on=["subscriber_id", "churned"],
    how="left"
)
print("\nTest subscribers:", len(test_subscribers))
print("Missing subscriber records:", test_subscribers["monthly_recharge_inr"].isna().sum())

# Step 3: Predict next-cycle recharge using best Ridge model
X_risk = test_subscribers[features]

predicted_recharge = best_ridge.predict(X_risk)

test_subscribers["predicted_next_recharge_inr"] = predicted_recharge
# Step 4: Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"] *
    test_subscribers["predicted_next_recharge_inr"]
)
# Step 5: Select top 15 subscribers
priority_list = test_subscribers.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)
priority_list = priority_list[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]]
# Step 6: Save the priority list
priority_list.to_csv(
    "outputs/retention_priority.csv",
    index=False
)
# Step 7: Display results
print("\nTop 15 Retention Priority Subscribers:")
print(priority_list.round(2).to_string(index=False))
print("\nTotal Revenue at Risk:")
print(round(priority_list["revenue_at_risk_inr"].sum(), 2))
print("\nActually Churned Subscribers in Top 15:")
print(priority_list["churned"].sum())
print("\nSaved: outputs/retention_priority.csv")
print("Rows:", len(priority_list))
print("Columns:", priority_list.columns.tolist())