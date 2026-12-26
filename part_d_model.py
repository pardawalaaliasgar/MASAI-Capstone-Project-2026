import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_CANDIDATES + ["line", "contract"]
TARGET = "churned"
LEAK_FEATURES = ["retention_offer_declined", "cancellation_reason"]


def make_pipeline(model) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def make_logistic_regression(class_weight=None) -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE, class_weight=class_weight
    )


def main() -> None:
    data = pd.read_csv(FEATURES_PATH)
    if len(data) != 2388:
        raise ValueError(f"Expected 2388 subscribers, found {len(data)}")
    if data["subscriber_id"].tolist() != sorted(data["subscriber_id"].tolist()):
        raise ValueError("Subscriber feature rows must remain in subscriber_id order")

    for column in ("tickets_90d", "high_priority_tickets"):
        data[column] = data[column].fillna(0)

    y = data[TARGET].astype(int)
    X = pd.get_dummies(
        data[CANDIDATES], columns=["line", "contract"], drop_first=True
    ).astype(float)
    if X.shape[1] != 12:
        raise ValueError(f"Expected 12 encoded clean features, found {X.shape[1]}")

    indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

    lazy_predictions = np.zeros(len(y_test), dtype=int)
    baseline = {
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, lazy_predictions)),
        "lazy_recall": float(recall_score(y_test, lazy_predictions, zero_division=0)),
    }

    leakage_data = data[NUMERIC_CANDIDATES].copy()
    leakage_data["avg_resolution_hours"] = leakage_data[
        "avg_resolution_hours"
    ].fillna(leakage_data["avg_resolution_hours"].median())
    leakage_data["retention_offer_declined"] = data[
        "retention_offer_declined"
    ].astype(float)
    leakage_data["cancellation_reason"] = (
        data["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
    )
    leakage_rows = []
    for feature in NUMERIC_CANDIDATES + LEAK_FEATURES:
        auc = roc_auc_score(y, leakage_data[feature])
        direction_free_auc = max(auc, 1 - auc)
        leakage_rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": bool(direction_free_auc >= 0.90),
            }
        )

    clean_lr = make_pipeline(make_logistic_regression())
    clean_lr.fit(X_train, y_train)
    clean_test_probabilities = clean_lr.predict_proba(X_test)[:, 1]
    leakage_X = X.copy()
    for feature in LEAK_FEATURES:
        leakage_X[feature] = leakage_data[feature].to_numpy()
    leakage_lr = make_pipeline(make_logistic_regression())
    leakage_lr.fit(leakage_X.iloc[train_indices], y_train)
    leakage_test_probabilities = leakage_lr.predict_proba(
        leakage_X.iloc[test_indices]
    )[:, 1]
    leakage_comparison = []
    for variant, probabilities, fitted_model in (
        ("clean", clean_test_probabilities, clean_lr),
        ("with_leaks", leakage_test_probabilities, leakage_lr),
    ):
        coefficients = np.abs(fitted_model.named_steps["model"].coef_[0])
        largest_index = int(np.argmax(coefficients))
        other_coefficients = np.delete(coefficients, largest_index)
        leakage_comparison.append(
            {
                "variant": variant,
                "test_auc": roc_auc_score(y_test, probabilities),
                "largest_abs_coefficient": coefficients[largest_index],
                "median_abs_other_coefficients": np.median(other_coefficients),
            }
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = [
        ("lr", make_logistic_regression()),
        *[
            (f"knn_k{k}", KNeighborsClassifier(n_neighbors=k, p=2))
            for k in (3, 5, 7, 9, 11)
        ],
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        (
            "dt_entropy_d4",
            DecisionTreeClassifier(
                criterion="entropy", max_depth=4, random_state=42
            ),
        ),
        *[
            (
                f"rf_{n_estimators}",
                RandomForestClassifier(
                    n_estimators=n_estimators, random_state=RANDOM_STATE
                ),
            )
            for n_estimators in (10, 20, 50, 100)
        ],
        *[
            (
                f"gb_lr{learning_rate}",
                GradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_depth=3,
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                ),
            )
            for learning_rate in (0.1, 0.5)
        ],
    ]
    scoring = {"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"}
    comparison_rows = []
    for name, model in models:
        cv_results = cross_validate(
            make_pipeline(clone(model)),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
        )
        auc_mean = cv_results["test_auc"].mean()
        auc_std = cv_results["test_auc"].std(ddof=1)
        comparison_rows.append(
            {
                "model": name,
                "cv_f1_mean": cv_results["test_f1"].mean(),
                "cv_f1_std": cv_results["test_f1"].std(ddof=1),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2 * auc_std,
                "cv_auc_high": auc_mean + 2 * auc_std,
                "cv_accuracy_mean": cv_results["test_accuracy"].mean(),
                "train_accuracy_mean": cv_results["train_accuracy"].mean(),
                "fit_seconds_mean": cv_results["fit_time"].mean(),
            }
        )

    imbalance_rows = []
    for strategy, class_weight in (
        ("none", None),
        ("class_weight_balanced", "balanced"),
    ):
        fitted = make_pipeline(make_logistic_regression(class_weight=class_weight))
        fitted.fit(X_train, y_train)
        predictions = fitted.predict(X_test)
        probabilities = fitted.predict_proba(X_test)[:, 1]
        imbalance_rows.append(
            {
                "strategy": strategy,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )

    smote_preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_train_scaled = smote_preprocessor.fit_transform(X_train)
    X_test_scaled = smote_preprocessor.transform(X_test)
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(
        X_train_scaled, y_train
    )
    smote_model = make_logistic_regression()
    smote_model.fit(X_train_resampled, y_train_resampled)
    smote_predictions = smote_model.predict(X_test_scaled)
    smote_probabilities = smote_model.predict_proba(X_test_scaled)[:, 1]
    imbalance_rows.append(
        {
            "strategy": "smote",
            "accuracy": accuracy_score(y_test, smote_predictions),
            "precision": precision_score(y_test, smote_predictions, zero_division=0),
            "recall": recall_score(y_test, smote_predictions, zero_division=0),
            "f1": f1_score(y_test, smote_predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, smote_probabilities),
        }
    )
    baseline["smote_train_rows"] = int(len(y_train_resampled))
    baseline["smote_train_churners"] = int(y_train_resampled.sum())

    threshold_rows = []
    for threshold in np.round(np.arange(0.10, 0.701, 0.05), 2):
        predictions = (clean_test_probabilities >= threshold).astype(int)
        true_positives = int(((predictions == 1) & (y_test.to_numpy() == 1)).sum())
        false_positives = int(((predictions == 1) & (y_test.to_numpy() == 0)).sum())
        false_negatives = int(((predictions == 0) & (y_test.to_numpy() == 1)).sum())
        threshold_rows.append(
            {
                "threshold": threshold,
                "tp": true_positives,
                "fp": false_positives,
                "fn": false_negatives,
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "net_value_inr": (
                    true_positives * RETENTION_RATE * RETAINED_VALUE_INR
                    - (true_positives + false_positives) * CONTACT_COST_INR
                ),
            }
        )
    threshold_frame = pd.DataFrame(threshold_rows)
    max_net_index = int(np.argmax(threshold_frame["net_value_inr"].to_numpy()))
    max_f1 = threshold_frame["f1"].max()
    f1_optimal_index = int(
        threshold_frame.index[threshold_frame["f1"] == max_f1][0]
    )
    chosen_threshold = float(threshold_frame.iloc[max_net_index]["threshold"])
    chosen_threshold_summary = {
        "threshold": chosen_threshold,
        "net_value_inr": int(
            threshold_frame.iloc[max_net_index]["net_value_inr"]
        ),
        "f1_optimal_threshold": float(
            threshold_frame.iloc[f1_optimal_index]["threshold"]
        ),
        "net_value_at_f1_optimal_inr": int(
            threshold_frame.iloc[f1_optimal_index]["net_value_inr"]
        ),
    }

    coefficients = clean_lr.named_steps["model"].coef_[0]
    coefficient_frame = pd.DataFrame(
        {"feature": X.columns, "coefficient": coefficients}
    )

    oof_probabilities = cross_val_predict(
        make_pipeline(make_logistic_regression()),
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    risk_bands = np.where(
        oof_probabilities >= chosen_threshold,
        "High",
        np.where(oof_probabilities >= chosen_threshold / 2, "Medium", "Low"),
    )
    churn_scores = pd.DataFrame(
        {
            "subscriber_id": data["subscriber_id"],
            "churn_probability": np.round(oof_probabilities, 4),
            "risk_band": risk_bands,
        }
    )
    score_summary = {"oof_roc_auc": roc_auc_score(y, oof_probabilities)}
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ("High", "Medium", "Low"):
        selected = risk_bands == band
        rows_per_band[band] = int(selected.sum())
        churn_rate_per_band[band] = (
            float(y.to_numpy()[selected].mean()) if selected.any() else 0.0
        )
    score_summary.update(
        {
            "threshold": chosen_threshold,
            "rows_per_band": rows_per_band,
            "churn_rate_per_band": churn_rate_per_band,
        }
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "split_and_baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(
        leakage_rows, columns=["feature", "single_feature_auc", "flagged"]
    ).to_csv(OUTPUT_DIR / "leakage_scan.csv", index=False)
    pd.DataFrame(
        leakage_comparison,
        columns=[
            "variant",
            "test_auc",
            "largest_abs_coefficient",
            "median_abs_other_coefficients",
        ],
    ).to_csv(OUTPUT_DIR / "leakage_model_comparison.csv", index=False)
    pd.DataFrame(
        comparison_rows,
        columns=[
            "model",
            "cv_f1_mean",
            "cv_f1_std",
            "cv_auc_mean",
            "cv_auc_std",
            "cv_auc_low",
            "cv_auc_high",
            "cv_accuracy_mean",
            "train_accuracy_mean",
            "fit_seconds_mean",
        ],
    ).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(
        imbalance_rows,
        columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
    ).to_csv(OUTPUT_DIR / "imbalance_comparison.csv", index=False)
    threshold_frame.to_csv(OUTPUT_DIR / "threshold_table.csv", index=False)
    (OUTPUT_DIR / "chosen_threshold.json").write_text(
        json.dumps(chosen_threshold_summary, indent=2) + "\n", encoding="utf-8"
    )
    coefficient_frame.to_csv(OUTPUT_DIR / "lr_coefficients.csv", index=False)
    churn_scores.to_csv(OUTPUT_DIR / "churn_scores.csv", index=False)
    (OUTPUT_DIR / "churn_scores_summary.json").write_text(
        json.dumps(score_summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(baseline, indent=2))
    print(pd.DataFrame(leakage_rows).to_string(index=False))
    print(pd.DataFrame(leakage_comparison).to_string(index=False))
    print(pd.DataFrame(comparison_rows).to_string(index=False))
    print(pd.DataFrame(imbalance_rows).to_string(index=False))
    print(threshold_frame.to_string(index=False))
    print(json.dumps(chosen_threshold_summary, indent=2))
    print(json.dumps(score_summary, indent=2))


if __name__ == "__main__":
    main()
