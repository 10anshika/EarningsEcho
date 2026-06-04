"""settings.py
Global configuration constants for EarningsEcho.

Percentile thresholds are statistically honest on a small corpus —
they guarantee roughly equal numbers of HIGH / LOW signals regardless
of the absolute EW_Risk_Score distribution.

Weight versioning rationale
---------------------------
The ablation study tested 8 configurations on n=106 directional samples.
Equal weights (V2) achieved 57.55% directional accuracy versus 54.72% for
the original V1 split, a +2.83 percentage point improvement. For that reason,
V2 is now the default live configuration.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

ROOT_DIR: Path = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Signal assignment — percentile-based
# ---------------------------------------------------------------------------

PERCENTILE_HIGH: int = 80
PERCENTILE_LOW: int = 20

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

PRIMARY_WINDOW: str = "5d"   # headline return window: '1d', '3d', or '5d'

# ---------------------------------------------------------------------------
# Composite-score weights (versioned)
# ---------------------------------------------------------------------------
WEIGHTS_V1: dict[str, float] = {
    "hedging": 0.40,
    "negative_sentiment": 0.35,
    "backward_ratio": 0.25,
}

WEIGHTS_V2: dict[str, float] = {
    "hedging": 1 / 3,
    "negative_sentiment": 1 / 3,
    "backward_ratio": 1 / 3,
}

WEIGHTS_V3: dict[str, float] = {
    "hedging": 0.30,
    "negative_sentiment": 0.35,
    "backward_ratio": 0.20,
    "pr_qa_divergence": 0.15,
}


def load_best_weights_from_grid() -> dict[str, float]:
    """Load the top-row weights from data/ablation_grid_results.csv.

    If the grid file doesn't exist or can't be parsed, falls back to WEIGHTS_V3.

    Returns
    -------
    dict[str, float] with keys:
      - hedging
      - negative_sentiment
      - backward_ratio
      - pr_qa_divergence
    """
    grid_path = ROOT_DIR / "data" / "ablation_grid_results.csv"
    try:
        if not grid_path.exists():
            logger.warning(f"Grid file not found: {grid_path}. Falling back to WEIGHTS_V3")
            return dict(WEIGHTS_V3)

        # Expect columns: w_hedging, w_negative_sentiment, w_backward_ratio, w_pr_qa_divergence
        import pandas as pd

        df = pd.read_csv(grid_path)
        if df.empty:
            logger.warning(f"Grid file is empty: {grid_path}. Falling back to WEIGHTS_V3")
            return dict(WEIGHTS_V3)

        top = df.iloc[0]
        return {
            "hedging": float(top.get("w_hedging", WEIGHTS_V3.get("hedging", 0.0))),
            "negative_sentiment": float(top.get("w_negative_sentiment", WEIGHTS_V3.get("negative_sentiment", 0.0))),
            "backward_ratio": float(top.get("w_backward_ratio", WEIGHTS_V3.get("backward_ratio", 0.0))),
            "pr_qa_divergence": float(top.get("w_pr_qa_divergence", WEIGHTS_V3.get("pr_qa_divergence", 0.0))),
        }
    except Exception as exc:
        logger.warning(f"Failed loading grid weights from {grid_path}: {exc}. Falling back to WEIGHTS_V3")
        return dict(WEIGHTS_V3)


ACTIVE_WEIGHTS: dict[str, float] = load_best_weights_from_grid()
MODEL_VERSION: str = "v3"

logger.debug(f"Loaded EarningsEcho settings MODEL_VERSION={MODEL_VERSION}")

