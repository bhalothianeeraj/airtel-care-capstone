"""Part D — Churn Model, Leakage Check, Imbalance Handling, Cost Thresholding, and Scoring."""

import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FEATURES_PATH = "outputs/subscriber_features.csv"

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
CATEGORICAL_CANDIDATES = ["line", "contract"]
CLEAN_CANDIDATES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES


def load_features_df(path: str = FEATURES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    return df


def build_clean_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.get_dummies(
        df[CLEAN_CANDIDATES],
        columns=CATEGORICAL_CANDIDATES,
        drop_first=True,
    ).astype(float)
    return X


def make_lr_pipeline() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )


def task1_split_and_baseline(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    lazy_preds = np.zeros(len(y_test), dtype=int)
    baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_preds, zero_division=0)),
    }
    return X_train, X_test, y_train, y_test, baseline


def task2_leakage_scan(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    y_all: pd.Series,
) -> None:
    scan_cols = NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []
    for col in scan_cols:
        if col == "cancellation_reason":
            s = df[col].fillna("").astype(str).str.strip().ne("").astype(float)
        else:
            s = df[col].astype(float)
            if s.isna().any():
                s = s.fillna(s.median())
        auc_raw = float(roc_auc_score(y_all, s.to_numpy()))
        auc_dir_free = max(auc_raw, 1.0 - auc_raw)
        scan_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(auc_dir_free, 4),
                "flagged": bool(auc_dir_free >= 0.90),
            }
        )
    pd.DataFrame(scan_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Clean model comparison
    clean_pipe = make_lr_pipeline()
    clean_pipe.fit(X_train, y_train)
    clean_probs = clean_pipe.predict_proba(X_test)[:, 1]
    clean_auc = float(roc_auc_score(y_test, clean_probs))
    clean_coefs = np.abs(clean_pipe.named_steps["logisticregression"].coef_[0])

    # With leaks comparison
    leak_extra = pd.DataFrame(
        {
            "retention_offer_declined": df["retention_offer_declined"].astype(float),
            "cancellation_reason_present": df["cancellation_reason"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .astype(float),
        },
        index=df.index,
    )
    X_leaks = pd.concat([X, leak_extra] if "X" in globals() else [
        build_clean_matrix(df),
        leak_extra,
    ], axis=1)
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
        X_leaks,
        y_all,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    leak_pipe = make_lr_pipeline()
    leak_pipe.fit(X_tr_l, y_tr_l)
    leak_probs = leak_pipe.predict_proba(X_te_l)[:, 1]
    leak_auc = float(roc_auc_score(y_te_l, leak_probs))
    leak_coefs = np.abs(leak_pipe.named_steps["logisticregression"].coef_[0])

    comp_rows = [
        {
            "variant": "clean",
            "test_auc": round(clean_auc, 4),
            "largest_abs_coefficient": round(float(np.max(clean_coefs)), 4),
            "median_abs_other_coefficients": round(
                float(np.median(np.sort(clean_coefs)[:-1])), 4
            ),
        },
        {
            "variant": "with_leaks",
            "test_auc": round(leak_auc, 4),
            "largest_abs_coefficient": round(float(np.max(leak_coefs)), 4),
            "median_abs_other_coefficients": round(
                float(np.median(np.sort(leak_coefs)[:-1])), 4
            ),
        },
    ]
    pd.DataFrame(comp_rows).to_csv("outputs/leakage_model_comparison.csv", index=False)


def get_models() -> dict[str, object]:
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=RANDOM_STATE
        ),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
    }


def task3_model_comparison(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, est in get_models().items():
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            est,
        )
        t0 = time.perf_counter()
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        elapsed = (time.perf_counter() - t0) / cv.get_n_splits()

        f1_mean = float(np.mean(scores["test_f1"]))
        f1_std = float(np.std(scores["test_f1"], ddof=1))
        auc_mean = float(np.mean(scores["test_roc_auc"]))
        auc_std = float(np.std(scores["test_roc_auc"], ddof=1))

        rows.append(
            {
                "model": name,
                "cv_f1_mean": round(f1_mean, 4),
                "cv_f1_std": round(f1_std, 4),
                "cv_auc_mean": round(auc_mean, 4),
                "cv_auc_std": round(auc_std, 4),
                "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
                "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
                "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
                "train_accuracy_mean": round(float(np.mean(scores["train_accuracy"])), 4),
                "fit_seconds_mean": round(elapsed, 6),
            }
        )
    pd.DataFrame(rows).to_csv("outputs/model_comparison.csv", index=False)


def task4_imbalance_comparison(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    baseline: dict,
):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    # (a) none
    clf_none = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf_none.fit(X_tr_scaled, y_train)
    probs_none = clf_none.predict_proba(X_te_scaled)[:, 1]

    # (b) class_weight="balanced"
    clf_bal = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    clf_bal.fit(X_tr_scaled, y_train)
    probs_bal = clf_bal.predict_proba(X_te_scaled)[:, 1]

    # (c) SMOTE on scaled training rows only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_scaled, y_train)
    baseline["smote_train_rows"] = int(len(X_tr_smote))
    baseline["smote_train_churners"] = int(np.sum(y_tr_smote))

    clf_smote = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf_smote.fit(X_tr_smote, y_tr_smote)
    probs_smote = clf_smote.predict_proba(X_te_scaled)[:, 1]

    imb_rows = []
    for strat_name, probs in [
        ("none", probs_none),
        ("class_weight_balanced", probs_bal),
        ("smote", probs_smote),
    ]:
        preds = (probs >= 0.5).astype(int)
        imb_rows.append(
            {
                "strategy": strat_name,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            }
        )
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    return probs_none


def task5_threshold_selection(y_test: pd.Series, test_probs: np.ndarray) -> float:
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10 to 0.70
    y_arr = y_test.to_numpy(dtype=int)

    table_rows = []
    for th in thresholds:
        pred = (test_probs >= th).astype(int)
        tp = int(((pred == 1) & (y_arr == 1)).sum())
        fp = int(((pred == 1) & (y_arr == 0)).sum())
        fn = int(((pred == 0) & (y_arr == 1)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800.0 - (tp + fp) * 500.0

        table_rows.append(
            {
                "threshold": th,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "net_value_inr": round(float(net_val), 2),
            }
        )

    thresh_df = pd.DataFrame(table_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_net_idx = int(thresh_df["net_value_inr"].idxmax())
    best_net_row = thresh_df.loc[best_net_idx]

    # Highest F1; on a tie, lower threshold wins (thresholds are ascending)
    max_f1 = thresh_df["f1"].max()
    best_f1_row = thresh_df.loc[thresh_df["f1"] == max_f1].iloc[0]

    chosen_th = float(best_net_row["threshold"])
    chosen_out = {
        "threshold": chosen_th,
        "net_value_inr": round(float(best_net_row["net_value_inr"]), 2),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": round(float(best_f1_row["net_value_inr"]), 2),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    return chosen_th


def task6_coefficients_and_scoring(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    chosen_th: float,
) -> None:
    lr_pipe = make_lr_pipeline()
    lr_pipe.fit(X_train, y_train)
    coefs = lr_pipe.named_steps["logisticregression"].coef_[0]

    coef_rows = [
        {"feature": feat, "coefficient": round(float(c), 4)}
        for feat, c in zip(X.columns, coefs)
    ]
    pd.DataFrame(coef_rows).to_csv("outputs/lr_coefficients.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        make_lr_pipeline(),
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    def assign_band(p: float) -> str:
        if p >= chosen_th:
            return "High"
        if p >= chosen_th / 2.0:
            return "Medium"
        return "Low"

    bands = [assign_band(float(p)) for p in oof_probs]
    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": np.round(oof_probs, 4),
            "risk_band": bands,
        }
    )
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    band_order = ["High", "Medium", "Low"]
    rows_per_band = {}
    churn_rate_per_band = {}
    y_arr = y.to_numpy(dtype=int)
    band_arr = np.array(bands)

    for b in band_order:
        mask = band_arr == b
        rows_per_band[b] = int(mask.sum())
        churn_rate_per_band[b] = (
            round(float(y_arr[mask].mean()), 4) if int(mask.sum()) > 0 else 0.0
        )

    summary_out = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": chosen_th,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    df = load_features_df()
    X = build_clean_matrix(df)
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test, baseline = task1_split_and_baseline(X, y)
    task2_leakage_scan(df, X_train, X_test, y_train, y_test, y)
    task3_model_comparison(X_train, y_train)
    test_probs_none = task4_imbalance_comparison(X_train, X_test, y_train, y_test, baseline)
    chosen_th = task5_threshold_selection(y_test, test_probs_none)
    task6_coefficients_and_scoring(df, X, y, X_train, y_train, chosen_th)

    print("Part D modeling complete.")


if __name__ == "__main__":
    main()