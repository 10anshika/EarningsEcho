"""Run all EarningsEcho experiment modules in a single reproducible command."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from src.experiments import run_ablation_study, run_ml_comparison, run_walkforward_backtest


def _original_accuracy() -> float:
    """Load original directional accuracy from backtest results."""
    df = pd.read_csv(Path("data") / "backtest_results.csv")
    directional = df[df["signal"] != "NEUTRAL"]["correct_5d"].dropna()
    if directional.empty:
        return float("nan")
    return float(directional.mean())


def run_full_accuracy_report() -> None:
    """Run full integration report (recompute → ablation → best weights → ML → walk-forward) and print winners."""
    import subprocess

    # a) python scripts/recompute_divergence.py
    logger.info("Recomputing pr_qa_divergence via scripts/recompute_divergence.py")
    subprocess.run(["python", "scripts/recompute_divergence.py"], check=True)

    # b) run ablation study (saves grid)
    logger.info("Running ablation study...")
    run_ablation_study()

    # c) load winning weights from grid
    from config.settings import load_best_weights_from_grid

    winning = load_best_weights_from_grid()
    print(
        "\n=== Winning Weights (from ablation_grid_results.csv) ===\n"
        f"hedging={winning['hedging']:.1f} sentiment={winning['negative_sentiment']:.1f} "
        f"vocab={winning['backward_ratio']:.1f} divergence={winning['pr_qa_divergence']:.1f}"
    )

    # d) run ml comparison (MF-only table)
    logger.info("Running ML comparison...")
    _ml_results_all, ml_results_mf = run_ml_comparison()

    # e) run walk-forward backtest
    logger.info("Running walk-forward backtest...")
    _, walkforward_acc = run_walkforward_backtest()

    # f) final summary
    df_backtest = pd.read_csv(Path("data") / "backtest_results.csv")
    dir_rows = df_backtest[df_backtest["signal"] != "NEUTRAL"]["actual_5d"].dropna()
    if len(dir_rows) > 1:
        sharpe = float(dir_rows.mean() / dir_rows.std()) * (252**0.5)
    else:
        sharpe = float("nan")

    walkforward_pct = (
        round(walkforward_acc * 100.0, 1)
        if walkforward_acc == walkforward_acc
        else float("nan")
    )

    print("\n=== EARNINGSECHO FINAL ACCURACY REPORT ===")
    if ml_results_mf is not None and isinstance(ml_results_mf, pd.DataFrame) and "model" in ml_results_mf.columns:
        # Keep existing behavior: prefer Ensemble_Soft if present
        mf_only_ensemble_accuracy = float("nan")
        ens_row = ml_results_mf[ml_results_mf["model"] == "Ensemble_Soft"]
        if not ens_row.empty:
            mf_only_ensemble_accuracy = float(ens_row.iloc[0]["accuracy"]) * 100.0
        else:
            non_rule = ml_results_mf[ml_results_mf["model"] != "RuleBaseline_P80P20"]
            if not non_rule.empty:
                best_ml_row = non_rule.sort_values("accuracy", ascending=False).iloc[0]
                mf_only_ensemble_accuracy = float(best_ml_row["accuracy"]) * 100.0

        if mf_only_ensemble_accuracy == mf_only_ensemble_accuracy:
            print(f"MF-only Ensemble accuracy: {mf_only_ensemble_accuracy:.1f}%")
        else:
            print("MF-only Ensemble accuracy: NaN%")
    else:
        print("MF-only Ensemble accuracy: NaN%")

    if walkforward_pct == walkforward_pct:
        print(f"Walk-forward directional accuracy: {walkforward_pct:.1f}%")
    else:
        print("Walk-forward directional accuracy: NaN%")

    if sharpe == sharpe:
        print(f"Signal Sharpe: {sharpe:.3f}")
    else:
        print("Signal Sharpe: NaN")


def main() -> None:
    """Execute all experiment studies and print a final summary."""
    logger.info("Running ML comparison...")
    ml_results_all, _ml_results_mf = run_ml_comparison()

    logger.info("Running ablation study...")
    run_ablation_study()

    logger.info("Running walk-forward backtest...")
    _, walkforward_acc = run_walkforward_backtest()

    original_acc = _original_accuracy()

    best_ml_row = ml_results_all[ml_results_all["model"] != "RuleBaseline_P80P20"].sort_values(
        "accuracy",
        ascending=False,
    ).iloc[0]

    summary = pd.DataFrame(
        [
            {"metric": "Original directional accuracy", "value": round(original_acc, 4)},
            {
                "metric": "Walk-forward directional accuracy",
                "value": round(walkforward_acc, 4),
            },
            {
                "metric": f"Best ML model accuracy ({best_ml_row['model']})",
                "value": round(float(best_ml_row["accuracy"]), 4),
            },
        ]
    )

    print("\n=== Final Experiment Summary ===")
    print(summary.to_string(index=False))
    print("\nArtifacts:")
    print("- data/ml_comparison_results.csv")
    print("- data/ablation_results.csv")
    print("- data/walkforward_results.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full-report", action="store_true")
    args = parser.parse_args()

    if args.full_report:
        run_full_accuracy_report()
    else:
        main()

