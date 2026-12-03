
import pandas as pd


def build_features(subscribers, recharges):
    """Create recharge features for subscribers."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    prediction_date = pd.Timestamp("2026-03-31")

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    start_date = prediction_date - pd.DateOffset(months=6)

    last_6_months = recharges[
        (recharges["recharge_date"] >= start_date) &
        (recharges["recharge_date"] <= prediction_date)
    ]

    success_recharges = last_6_months[
        last_6_months["status"] == "success"
    ]

    failed_recharges = last_6_months[
        last_6_months["status"] == "failed"
    ]

    success_count = success_recharges.groupby(
        "subscriber_id"
    ).size()

    failed_count = failed_recharges.groupby(
        "subscriber_id"
    ).size()

    last_success_date = success_recharges.groupby(
        "subscriber_id"
    )["recharge_date"].max()

    subscribers["n_success_6m"] = (
        subscribers["subscriber_id"].map(success_count).fillna(0)
    )

    subscribers["n_failed_6m"] = (
        subscribers["subscriber_id"].map(failed_count).fillna(0)
    )

    subscribers["last_success_date"] = (
        subscribers["subscriber_id"].map(last_success_date)
    )

    subscribers["recency_days"] = (
        prediction_date - subscribers["last_success_date"]
    ).dt.days

    return subscribers


def get_model_features(subscribers):
    """Select the same features used by the churn model."""

    return subscribers.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
            "last_success_date"
        ]
    )