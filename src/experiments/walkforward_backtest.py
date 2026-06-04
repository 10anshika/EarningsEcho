"""Walk-forward backtest comparing classic EW percentile rule vs ML classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import GradientBoostingClassifier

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
    "qa_sentiment_drop",
    "hedging_x_divergence",
    "negative_dominance",
    "mgmt_neg_ratio",
    "mgmt_pos_ratio",
]


def _assign_signal(score: float, high: float, low: float) -> str:
    """Assign tri-state signal for one score."""
    if score >= high:
        return "NEGATIVE"
    if score <= low:
        return "POSITIVE"
    return "NEUTRAL"


def _load_features_from_scores() -> pd.DataFrame:
    """Join score JSON derived features onto backtest rows by (ticker, call_date)."""
    backtest = pd.read_csv(_ROOT / "data" / "backtest_results.csv")
    backtest["call_date"] = pd.to_datetime(backtest["call_date"])

    # Build feature frame from score files
    rows: list[dict] = []
    for score_file in sorted((_ROOT / "data" / "scores").glob("*_score.json")):
        payload = json.loads(score_file.read_text(encoding="utf-8"))
        sentiment = payload.get("sentiment", {})
        rows.append(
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
            }
        )

    feat_df = pd.DataFrame(rows)
    merged = backtest.merge(feat_df, on=["ticker", "call_date"], how="left")

    # Ensure expected feature columns exist (old score runs might not have them)
    for col in FEATURES:
        if col not in merged.columns:
            merged[col] = 0.0

    merged[FEATURES] = merged[FEATURES].fillna(0.0)

    # target
    merged["target"] = (merged["actual_5d"] > 0).astype(int)
    return merged



def run_walkforward_backtest(
    out_path: str | Path = _ROOT / "data" / "walkforward_results.csv",
) -> tuple[pd.DataFrame, float]:
    """Expanding-window validation; prints rule vs ML accuracy."""
    df = _load_features_from_scores()
    df = df.sort_values("call_date").reset_index(drop=True)

    # Motley Fool / full transcripts only
    df_mf = df[df["sections_found"] == True].copy()  # noqa: E712
    df_mf = df_mf.sort_values("call_date").reset_index(drop=True)

    # Evaluate on full MF set (all rows) using expanding history.
    eval_df = df_mf.copy()

    MIN_HISTORY = 8

    rows: list[dict] = []

    for i in range(len(df_mf)):
        history = df_mf.iloc[:i]
        if len(history) < MIN_HISTORY:
            continue

        row = df_mf.iloc[i]
        if pd.isna(row["actual_5d"]):
            continue


        # --- Classic rule thresholds on ew_risk_score (uses all history rows) ---
        high = float(np.percentile(history["ew_risk_score"], PERCENTILE_HIGH))
        low = float(np.percentile(history["ew_risk_score"], PERCENTILE_LOW))

        rule_signal = _assign_signal(float(row["ew_risk_score"]), high, low)
        if rule_signal == "NEUTRAL" or pd.isna(row["actual_5d"]):
            rule_correct = False
            rule_directional = False
        else:
            rule_directional = True
            rule_correct = (
                (rule_signal == "POSITIVE" and row["actual_5d"] > 0)
                or (rule_signal == "NEGATIVE" and row["actual_5d"] < 0)
            )

        # --- ML model (GradientBoostingClassifier) ---
        X_hist = history[FEATURES]
        y_hist = history["target"]

        model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        model.fit(X_hist, y_hist)

        current_X = row[FEATURES].to_frame().T
        prob_up = float(model.predict_proba(current_X)[0][1])

        if prob_up > 0.55:
            ml_signal = "POSITIVE"
        elif prob_up < 0.45:
            ml_signal = "NEGATIVE"
        else:
            ml_signal = "NEUTRAL"

        if ml_signal == "NEUTRAL" or pd.isna(row["actual_5d"]):
            ml_correct = False
            ml_directional = False
        else:
            ml_directional = True
            ml_correct = (
                (ml_signal == "POSITIVE" and row["actual_5d"] > 0)
                or (ml_signal == "NEGATIVE" and row["actual_5d"] < 0)
            )

        rows.append(
            {
                "ticker": row["ticker"],
                "call_date": row["call_date"].date().isoformat(),
                "quarter": row["call_date"].to_period("Q").strftime("%YQ%q"),
                "ew_risk_score": row["ew_risk_score"],
                "actual_5d": row["actual_5d"],
                "rule_signal": rule_signal,
                "rule_correct": bool(rule_correct),
                "rule_directional": bool(rule_directional),
                "ml_prob_up": prob_up,
                "ml_signal": ml_signal,
                "ml_correct": bool(ml_correct),
                "ml_directional": bool(ml_directional),
            }
        )

    result_df = pd.DataFrame(rows)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)

    if result_df.empty:
        logger.warning("Walk-forward produced no directional evaluations.")
        return result_df, float("nan")

    # Print side-by-side accuracy + coverage
    rule_cov = float(result_df["rule_directional"].mean())
    ml_cov = float(result_df["ml_directional"].mean())

    rule_acc = float(result_df[result_df["rule_directional"]]["rule_correct"].mean()) if rule_cov > 0 else float("nan")
    ml_acc = float(result_df[result_df["ml_directional"]]["ml_correct"].mean()) if ml_cov > 0 else float("nan")

    print("\n=== Walk-forward comparison (Motley Fool transcripts only) ===")
    print(f"Rule (P80/P20)        : accuracy={rule_acc:.4f} coverage={rule_cov:.4f} n={len(result_df[result_df['rule_directional']])}")
    print(f"ML (GBDT prob bands) : accuracy={ml_acc:.4f} coverage={ml_cov:.4f} n={len(result_df[result_df['ml_directional']])}")

    logger.success(f"Walk-forward results saved -> {out_path}")
    return result_df, ml_acc


if __name__ == "__main__":
    run_walkforward_backtest()

