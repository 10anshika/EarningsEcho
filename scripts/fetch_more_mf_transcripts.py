"""Fetch Motley Fool full transcripts for all 31 EDGAR-only tickers.
Run once:
  python scripts/fetch_more_mf_transcripts.py

Skips tickers/dates already fetched (checks for existing score JSON).
Respects 0.5s delay per request.
After fetching, automatically runs parse + NLP score + backtest update.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(_ROOT))

from loguru import logger

from src.ingestion.motleyfool_fetcher import search_transcripts, TRANSCRIPT_CATALOG
from src.ingestion.transcript_parser import parse_transcript
from src.nlp.finbert_scorer import load_pipeline
from src.nlp.nlp_pipeline import analyze
from src.backtest.engine import run_backtest

TRANSCRIPTS_DIR = _ROOT / "data" / "transcripts"
SCORES_DIR = _ROOT / "data" / "scores"
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
SCORES_DIR.mkdir(parents=True, exist_ok=True)

NEW_TICKERS = [
    "AAPL",
    "ABBV",
    "ADBE",
    "AMZN",
    "AXP",
    "BAC",
    "BLK",
    "COP",
    "COST",
    "CRM",
    "CVX",
    "EOG",
    "GOOGL",
    "GS",
    "HD",
    "JNJ",
    "JPM",
    "LLY",
    "MDT",
    "META",
    "MPC",
    "MRK",
    "MS",
    "MSFT",
    "NVDA",
    "PSX",
    "TSLA",
    "UNH",
    "VLO",
    "XOM",
]


def score_exists(ticker: str, date: str) -> bool:
    return (SCORES_DIR / f"{ticker}_{date}_score.json").exists()


def main() -> None:
    logger.info("Loading FinBERT pipeline (once)...")
    pipe = load_pipeline()

    total_new = 0
    total_failed = 0

    for ticker in NEW_TICKERS:
        if ticker not in TRANSCRIPT_CATALOG:
            logger.warning(f"{ticker} not in TRANSCRIPT_CATALOG, skipping")
            continue

        logger.info(f"=== {ticker} ===")
        transcripts = search_transcripts(ticker, n=4)

        if not transcripts:
            logger.warning(f"{ticker}: no transcripts fetched from Motley Fool")
            total_failed += 1
            continue

        for t in transcripts:
            date = t["filed_date"]

            if score_exists(ticker, date):
                logger.debug(f"{ticker} {date}: already scored, skipping")
                continue

            slug = t["accession_number"].replace("-", "_")[:50]
            raw_path = TRANSCRIPTS_DIR / f"{ticker}_{date}_{slug}_mf.json"
            raw_path.write_text(json.dumps(t, indent=2), encoding="utf-8")

            # Parse
            try:
                parsed = parse_transcript(raw_path)
            except Exception as e:
                logger.warning(f"{ticker} {date}: parse error — {e}")
                total_failed += 1
                continue

            if not parsed.get("sections_found"):
                logger.warning(f"{ticker} {date}: sections_found=False, skipping (not a full transcript)")
                continue

            # Save parsed
            parsed_path = TRANSCRIPTS_DIR / f"{ticker}_{date}_parsed.json"
            parsed_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

            # Score with NLP pipeline
            try:
                score = analyze(parsed_path, pipe=pipe)
            except Exception as e:
                logger.warning(f"{ticker} {date}: NLP error — {e}")
                total_failed += 1
                continue

            # Compute new derived features immediately
            sentiment = score.get("sentiment", {})
            hedging_norm = float(score.get("hedging_norm", 0.0))
            pr_qa_divergence = float(score.get("pr_qa_divergence", 0.0))
            qa_neg = float(sentiment.get("qa_negative_ratio", 0.0))
            qa_pos = float(sentiment.get("qa_positive_ratio", 0.0))
            opening_neg = float(sentiment.get("opening_negative_ratio", 0.0))

            score["qa_sentiment_drop"] = round(max(0.0, qa_neg - opening_neg), 4)
            score["hedging_x_divergence"] = round(hedging_norm * pr_qa_divergence, 4)
            score["negative_dominance"] = round(min(qa_neg / (qa_pos + 1e-6), 10.0), 4)

            # Save score
            score_path = SCORES_DIR / f"{ticker}_{date}_score.json"
            score_path.write_text(json.dumps(score, indent=2, default=str), encoding="utf-8")
            logger.success(f"Scored {ticker} {date} — EW_Risk_Score={score.get('EW_Risk_Score',0):.1f}")
            total_new += 1

        time.sleep(0.5)

    logger.info(f"Done. New scores: {total_new}, failed: {total_failed}")

    logger.info("Rebuilding backtest_results.csv to include new transcripts...")
    run_backtest()
    logger.success("backtest_results.csv updated with new MF transcripts")


if __name__ == "__main__":
    main()

