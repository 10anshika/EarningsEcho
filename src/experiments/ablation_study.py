"""
Ablation study for EarningsEcho signal weight choices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(_ROOT))

from config.settings import PERCENTILE_HIGH, PERCENTILE_LOW
from src.nlp.composite_score import normalize_components


def _load_base_frame() -> pd.DataFrame:
    """Load normalized components from score JSON and target from backtest CSV."""
    backtest = pd.read_csv(_ROOT / "data" / "backtest_results.csv")
    backtest["call_date"] = pd.to_datetime(backtest["call_date"])
    backtest["target"] = (backtest["actual_5d"] > 0).astype(int)

    rows: list[dict] = []
    for score_file in sorted((_ROOT / "data" / "scores").glob("*_score.json")):
        payload = json.loads(score_file.read_text(encoding="utf-8"))
        sentiment = payload.get("sentiment", {})

        norm = normalize_components(
            hedging_density=float(payload.get("hedging", {}).get("hedging_density", 0.0)),
            negative_ratio=float(sentiment.get("overall_negative_ratio", 0.0)),
            backward_ratio=float(payload.get("vocab", {}).get("backward_ratio", 0.0)),
            sentiment_trajectory=float(sentiment.get("sentiment_trajectory", 0.0)),
        )

        rows.append(
            {
                "ticker": payload["ticker"],
                "call_date": pd.to_datetime(payload["date"]),
                "hedging_norm": float(norm["hedging_norm"]),
                "negative_sentiment_norm": float(norm["negative_sentiment_norm"]),
                "backward_ratio_norm": float(norm["backward_ratio_norm"]),
                "sentiment_trajectory_norm": float(norm["sentiment_trajectory_norm"] or 0.0),
                "pr_qa_divergence_norm": float(payload.get("pr_qa_divergence", 0.0)),
            }
        )

    components = pd.DataFrame(rows)
    merged = backtest.merge(components, on=["ticker", "call_date"], how="left")
    merged[
        [
            "hedging_norm",
            "negative_sentiment_norm",
            "backward_ratio_norm",
            "sentiment_trajectory_norm",
            "pr_qa_divergence_norm",
        ]
    ] = merged[
        [
            "hedging_norm",
            "negative_sentiment_norm",
            "backward_ratio_norm",
            "sentiment_trajectory_norm",
            "pr_qa_divergence_norm",
        ]
    ].fillna(0.0)

    return merged


def _directional_accuracy(df: pd.DataFrame, score_col: str) -> tuple[float, int, int]:
    """Compute P80/P20 directional accuracy for a synthetic score column."""
    high = float(np.percentile(df[score_col], PERCENTILE_HIGH))
    low = float(np.percentile(df[score_col], PERCENTILE_LOW))

    signal = np.where(
        df[score_col] >= high,
        "NEGATIVE",
        np.where(df[score_col] <= low, "POSITIVE", "NEUTRAL"),
    )
    directional = df.assign(signal=signal).query("signal != 'NEUTRAL'").copy()
    if directional.empty:
        return float("nan"), 0, 0

    pred_up = (directional["signal"] == "POSITIVE").astype(int)
    correct = (pred_up == directional["target"]).astype(int)
    return float(correct.mean()), int(correct.sum()), int(len(correct))


def run_ablation_study(out_path: str | Path = _ROOT / "data" / "ablation_grid_results.csv") -> pd.DataFrame:
    """Run 4-signal grid search and rank by directional accuracy."""
    df = _load_base_frame()

    # Weighted scoring uses sections_found==True only
    df_dir = df[df["sections_found"] == True].copy()  # noqa: E712
    if df_dir.empty:
        raise ValueError("No rows where sections_found==True; cannot run directional accuracy.")

    rows: list[dict] = []

    # Grid search
    for w_h in [i / 10 for i in range(0, 11)]:
        for w_s in [i / 10 for i in range(0, 11)]:
            if w_h + w_s > 1.0 + 1e-9:
                continue

            for w_v in [i / 10 for i in range(0, 11)]:
                if w_h + w_s + w_v > 1.0 + 1e-9:
                    continue

                w_d = round(1.0 - w_h - w_s - w_v, 1)


                if w_d < 0:
                    continue

                if abs(w_h + w_s + w_v + w_d - 1.0) > 0.01:
                    continue

                score_col = "score_grid"
                df_dir[score_col] = 100 * (
                    w_h * df_dir["hedging_norm"]
                    + w_s * df_dir["negative_sentiment_norm"]
                    + w_v * df_dir["backward_ratio_norm"]
                    + w_d * df_dir["pr_qa_divergence_norm"]
                )

                acc, _n_correct, n_directional = _directional_accuracy(df_dir, score_col)

                rows.append(
                    {
                        "w_hedging": round(w_h, 1),
                        "w_negative_sentiment": round(w_s, 1),
                        "w_backward_ratio": round(w_v, 1),
                        "w_pr_qa_divergence": round(w_d, 1),
                        "directional_accuracy": round(acc, 4),
                        "n_directional": int(n_directional),
                    }
                )

    results = pd.DataFrame(rows).sort_values("directional_accuracy", ascending=False)

    print("\n=== Ablation Grid Search (Top Combos by Directional Accuracy) ===")
    print(results.head(20).to_string(index=False))

    best = results.iloc[0]
    print(
        "\n=== BEST COMBO ===\n"
        f"hedging={best['w_hedging']:.1f}, negative_sentiment={best['w_negative_sentiment']:.1f}, "
        f"backward_ratio={best['w_backward_ratio']:.1f}, pr_qa_divergence={best['w_pr_qa_divergence']:.1f}\n"
        f"directional_accuracy={best['directional_accuracy']:.4f} (n_directional={int(best['n_directional'])})"
    )

    out_path = Path(_ROOT / "data" / "ablation_grid_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    logger.success(f"Ablation grid results saved -> {out_path}")

    return results


if __name__ == "__main__":
    run_ablation_study()

