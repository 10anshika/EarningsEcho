"""Recompute pr_qa_divergence for existing score JSON files.

One-off maintenance script.

- Iterates over data/scores/*_score.json
- Reads the stored `sentiment` sub-dict
- Recomputes pr_qa_divergence using cosine distance over:
    [opening_positive_ratio, opening_negative_ratio, opening_neutral_ratio] and
    [qa_positive_ratio, qa_negative_ratio, qa_neutral_ratio]
- Overwrites JSON file with the new field added (keeps all existing fields)
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.spatial.distance import cosine


_ROOT = Path(__file__).resolve().parents[1]
_SCORES_DIR = _ROOT / "data" / "scores"


def _compute_pr_qa_divergence(sentiment: dict) -> float:
    pr_vec = [
        sentiment.get("opening_positive_ratio", 0.0),
        sentiment.get("opening_negative_ratio", 0.0),
        sentiment.get("opening_neutral_ratio", 0.0),
    ]
    qa_vec = [
        sentiment.get("qa_positive_ratio", 0.0),
        sentiment.get("qa_negative_ratio", 0.0),
        sentiment.get("qa_neutral_ratio", 0.0),
    ]

    if (
        sum(pr_vec) == 0
        or sum(qa_vec) == 0
        or sentiment.get("qa_sentence_count", 0) == 0
    ):
        return 0.0
    return round(float(cosine(pr_vec, qa_vec)), 4)


def main() -> None:
    files = sorted(_SCORES_DIR.glob("*_score.json"))
    updated = 0

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        sentiment = data.get("sentiment", {})
        pr_qa_divergence = _compute_pr_qa_divergence(sentiment)

        if data.get("pr_qa_divergence", None) != pr_qa_divergence:
            updated += 1

        data["pr_qa_divergence"] = pr_qa_divergence
        fp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    # After existing pr_qa_divergence computation, add 3 derived features for all score JSONs.
    # (We compute them unconditionally so reruns are idempotent.)
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        sentiment = data.get("sentiment", {})

        hedging_norm = float(data.get("hedging_norm", 0.0))
        pr_qa_div = float(data.get("pr_qa_divergence", 0.0))

        qa_neg = float(sentiment.get("qa_negative_ratio", 0.0))
        qa_pos = float(sentiment.get("qa_positive_ratio", 0.0))
        opening_neg = float(sentiment.get("opening_negative_ratio", 0.0))

        data["qa_sentiment_drop"] = round(max(0.0, qa_neg - opening_neg), 4)
        data["hedging_x_divergence"] = round(hedging_norm * pr_qa_div, 4)
        data["negative_dominance"] = round(min(qa_neg / (qa_pos + 1e-6), 10.0), 4)

        fp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Updated pr_qa_divergence for {updated} file(s). Total files scanned: {len(files)}")
    print("Recomputed 3 new features (qa_sentiment_drop, hedging_x_divergence, negative_dominance) for all score files")


if __name__ == "__main__":
    main()

