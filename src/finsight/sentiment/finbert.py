"""Sentiment of earnings-call transcripts with FinBERT.

Needs: pip install -r requirements-extra.txt
Usage: python -m finsight.sentiment.finbert path/to/transcript.txt
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache


@lru_cache
def _pipe():
    from transformers import pipeline
    return pipeline("text-classification", model="ProsusAI/finbert", truncation=True)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


def transcript_sentiment(text: str) -> dict:
    sentences = split_sentences(text)
    preds = _pipe()(sentences, batch_size=32)
    counts = Counter(p["label"] for p in preds)
    n = max(len(preds), 1)
    return {
        "sentences": len(preds),
        "share": {k: round(v / n, 3) for k, v in counts.items()},
        "net_score": round((counts["positive"] - counts["negative"]) / n, 3),
        "most_negative": [s for s, p in zip(sentences, preds) if p["label"] == "negative"][:5],
    }


if __name__ == "__main__":
    print(transcript_sentiment(open(sys.argv[1], encoding="utf-8").read()))
