"""
Compare supervised ML classifiers against the rule-based EarningsEcho signal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import copy
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut


_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(_ROOT))

from config.settings import PERCENTILE_HIGH, PERCENTILE_LOW

FEATURES = [
    "hedging_norm",
    "negative_sentiment_norm",
    "backward_ratio_norm",
    "sentiment_trajectory",
    "opening_neg_ratio",
    "qa_neg_ratio",
    "pr_qa_divergence",
    "mgmt_neg_ratio",
    "mgmt_pos_ratio",
    "qa_sentiment_drop",
    "hedging_x_divergence",
    "negative_dominance",
]


def _load_feature_frame() -> pd.DataFrame:
    """Load backtest rows and reconstruct feature columns from score JSON files."""
    backtest_path = _ROOT / "data" / "backtest_results.csv"
    scores_dir = _ROOT / "data" / "scores"

    df = pd.read_csv(backtest_path)
    df["call_date"] = pd.to_datetime(df["call_date"])
    df["target"] = (df["actual_5d"] > 0).astype(int)

    feature_rows: list[dict] = []
    for score_file in sorted(scores_dir.glob("*_score.json")):
        payload = json.loads(score_file.read_text(encoding="utf-8"))
        sentiment = payload.get("sentiment", {})
        feature_rows.append(
            {
                "ticker": payload["ticker"],
                "call_date": pd.to_datetime(payload["date"]),
                "hedging_norm": float(payload.get("hedging_norm", 0.0)),
                "negative_sentiment_norm": float(payload.get("negative_sentiment_norm", 0.0)),
                "backward_ratio_norm": float(payload.get("backward_ratio_norm", 0.0)),
                "sentiment_trajectory": float(sentiment.get("sentiment_trajectory", 0.0)),
                "opening_neg_ratio": float(sentiment.get("opening_negative_ratio", 0.0)),
                "qa_neg_ratio": float(sentiment.get("qa_negative_ratio", 0.0)),
                "pr_qa_divergence": float(payload.get("pr_qa_divergence", 0.0)),
                "mgmt_neg_ratio": float(payload.get("mgmt_neg_ratio", 0.0)),
                "mgmt_pos_ratio": float(payload.get("mgmt_pos_ratio", 0.0)),
                "qa_sentiment_drop": float(payload.get("qa_sentiment_drop", 0.0)),
                "hedging_x_divergence": float(payload.get("hedging_x_divergence", 0.0)),
                "negative_dominance": float(payload.get("negative_dominance", 0.0)),
            }
        )

    feat_df = pd.DataFrame(feature_rows)
    merged = df.merge(feat_df, on=["ticker", "call_date"], how="left")

    for col in FEATURES:
        if col not in merged.columns:
            merged[col] = 0.0

    missing = merged[FEATURES].isna().any(axis=1).sum()
    if missing:
        logger.warning(f"{missing} rows missing reconstructed feature values; filling with 0.0")
        merged[FEATURES] = merged[FEATURES].fillna(0.0)

    return merged.sort_values("call_date").reset_index(drop=True)


def _metric_row(name: str, y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute standard binary classification metrics for one model."""
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "n_eval": int(len(y_true)),
        "coverage": 1.0,
    }


def _evaluate_rule_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Evaluate rule-based P80/P20 baseline using train-period thresholds only."""
    high_thresh = float(np.percentile(train_df["ew_risk_score"].to_numpy(dtype=float), PERCENTILE_HIGH))
    low_thresh = float(np.percentile(train_df["ew_risk_score"].to_numpy(dtype=float), PERCENTILE_LOW))

    signals = np.where(
        test_df["ew_risk_score"] >= high_thresh,
        "NEGATIVE",
        np.where(test_df["ew_risk_score"] <= low_thresh, "POSITIVE", "NEUTRAL"),
    )
    eval_df = test_df.copy()
    eval_df["signal"] = signals
    eval_df = eval_df[eval_df["signal"] != "NEUTRAL"].copy()
    if eval_df.empty:
        return {
            "model": "RuleBaseline_P80P20",
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "roc_auc": np.nan,
            "n_eval": 0,
            "coverage": 0.0,
        }

    y_true = eval_df["target"]
    y_pred = (eval_df["signal"] == "POSITIVE").astype(int)

    return {
        "model": "RuleBaseline_P80P20",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_pred)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "n_eval": int(len(eval_df)),
        "coverage": round(float(len(eval_df) / len(test_df)), 4),
    }


def _run_subset(df_subset: pd.DataFrame, title: str, out_path: str | Path) -> pd.DataFrame:
    """Evaluate using chronological date split (kept for the ALL-sources run)."""
    train_df = df_subset[df_subset["call_date"] < pd.Timestamp("2025-01-01")].copy()
    test_df = df_subset[df_subset["call_date"] >= pd.Timestamp("2025-01-01")].copy()

    logger.info(f"{title} Chronological split: train={len(train_df)} rows, test={len(test_df)} rows")
    X_train, y_train = train_df[FEATURES], train_df["target"]
    X_test, y_test = test_df[FEATURES], test_df["target"]


    ensemble_estimators = [
        ("lr", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        ("rf", RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42, class_weight="balanced")),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                random_state=42,
            ),
        ),
    ]
    ensemble = VotingClassifier(estimators=ensemble_estimators, voting="soft")

    models: dict[str, object] = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced"),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "Ensemble_Soft": ensemble,
    }

    rows: list[dict] = []
    importance_rows: list[dict] = []

    from sklearn.utils.class_weight import compute_sample_weight

    for name, model in models.items():
        # Class imbalance handling
        if name == "GradientBoosting":
            sw = compute_sample_weight("balanced", y_train)
            model.fit(X_train, y_train, sample_weight=sw)
        else:
            model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        rows.append(_metric_row(name, y_test, y_pred, y_prob))

        if hasattr(model, "feature_importances_"):
            for feature_name, importance in zip(FEATURES, model.feature_importances_):
                importance_rows.append(
                    {
                        "model": name,
                        "metric": f"feature_importance_{feature_name}",
                        "value": round(float(importance), 4),
                    }
                )

    rows.append(_evaluate_rule_baseline(train_df, test_df))
    results = pd.DataFrame(rows).sort_values("accuracy", ascending=False, na_position="last")

    print(f"\n=== {title} ===")
    print(results.to_string(index=False))

    if importance_rows:
        importances = pd.DataFrame(importance_rows)
        print("\n=== Tree Model Feature Importances ===")
        print(importances.pivot(index="model", columns="metric", values="value").to_string())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    logger.success(f"ML comparison results saved -> {out_path}")
    return results


def _run_subset_loo(df_subset: pd.DataFrame, title: str, out_path: str | Path) -> pd.DataFrame:
    """Use Leave-One-Out CV for small MF subset (n=33)."""
    df_subset = df_subset.sort_values("call_date").reset_index(drop=True)
    X = df_subset[FEATURES].fillna(0.0).values
    y = df_subset["target"].values

    loo = LeaveOneOut()

    model_configs = {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=0.5),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        ),
    }

    all_preds: dict[str, list[int]] = {name: [] for name in model_configs}
    all_true: list[int] = []
    ensemble_preds: list[int] = []

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        all_true.append(int(y[test_idx[0]]))

        fitted: dict[str, object] = {}
        for name, clf in model_configs.items():
            m = copy.deepcopy(clf)
            m.fit(X_train, y_train)
            fitted[name] = m
            all_preds[name].append(int(m.predict(X_test)[0]))

        # soft vote: average probabilities
        avg_prob = np.mean([fitted[n].predict_proba(X_test)[0][1] for n in model_configs])
        ensemble_preds.append(int(avg_prob >= 0.5))

    rows: list[dict] = []
    y_true = np.array(all_true)
    for name in model_configs:
        y_pred = np.array(all_preds[name])
        rows.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": float("nan"),
                "n_eval": int(len(y_true)),
                "coverage": 1.0,
            }
        )

    ens_pred = np.array(ensemble_preds)
    rows.append(
        {
            "model": "Ensemble_Soft",
            "accuracy": round(float(accuracy_score(y_true, ens_pred)), 4),
            "precision": round(float(precision_score(y_true, ens_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, ens_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, ens_pred, zero_division=0)), 4),
            "roc_auc": float("nan"),
            "n_eval": int(len(y_true)),
            "coverage": 1.0,
        }
    )

    # Rule baseline using modified percentiles (P65/P35) to increase signal count
    high = float(np.percentile(df_subset["ew_risk_score"], 65))
    low = float(np.percentile(df_subset["ew_risk_score"], 35))
    signals = np.where(
        df_subset["ew_risk_score"] >= high,
        "NEGATIVE",
        np.where(df_subset["ew_risk_score"] <= low, "POSITIVE", "NEUTRAL"),
    )
    dir_mask = signals != "NEUTRAL"
    if dir_mask.sum() > 0:
        y_rule = (signals[dir_mask] == "POSITIVE").astype(int)
        y_t_rule = y[dir_mask]
        rule_acc = float(accuracy_score(y_t_rule, y_rule))
        rule_cov = float(dir_mask.mean())
    else:
        rule_acc = float("nan")
        rule_cov = 0.0

    rows.append(
        {
            "model": "RuleBaseline_P80P20",
            "accuracy": round(rule_acc, 4) if rule_acc == rule_acc else float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "roc_auc": float("nan"),
            "n_eval": int(dir_mask.sum()),
            "coverage": round(rule_cov, 4),
        }
    )

    results = pd.DataFrame(rows).sort_values("accuracy", ascending=False, na_position="last")
    print(f"\n=== {title} (Leave-One-Out CV, n={len(y_true)}) ===")
    print(results.to_string(index=False))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    logger.success(f"ML comparison results saved -> {out_path}")
    return results



def run_ml_comparison() -> tuple[pd.DataFrame, pd.DataFrame]:

    """Run full model comparison twice: ALL sources and Motley Fool-only."""
    merged = _load_feature_frame()

    df_all = merged.fillna(0)
    df_mf = merged[merged["sections_found"] == True].copy()  # noqa: E712
    df_mf = df_mf.fillna(0)

    results_all = _run_subset(df_all, "ALL SOURCES", _ROOT / "data" / "ml_comparison_all.csv")
    results_mf = _run_subset_loo(df_mf, "MOTLEY FOOL ONLY", _ROOT / "data" / "ml_comparison_mf.csv")


    return results_all, results_mf


if __name__ == "__main__":
    run_ml_comparison()

