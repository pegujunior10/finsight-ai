"""Combine keyword and vector results, optionally rerank, and filter by metadata."""
from __future__ import annotations

import json


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge several ranked id lists. Items ranked high in any list rise to the top."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    """mode: bm25 | vector | hybrid | hybrid_rerank"""

    def __init__(self, cfg: dict, mode: str | None = None):
        self.cfg = cfg
        self.mode = mode or cfg["retrieval"]["mode"]
        path = cfg["paths"]["processed"] / "chunks.jsonl"
        with open(path, encoding="utf-8") as f:
            self.chunks = {c["id"]: c for c in map(json.loads, f)}
        self._bm25 = self._vector = self._reranker = None

    def _filter(self, company: str | None, fiscal_year: str | None) -> set[str] | None:
        if not company and not fiscal_year:
            return None
        return {cid for cid, c in self.chunks.items()
                if (not company or c["company"].lower() == company.lower())
                and (not fiscal_year or c["fiscal_year"].lower() == fiscal_year.lower())}

    def search(self, query: str, company: str | None = None, fiscal_year: str | None = None,
               k: int | None = None) -> list[dict]:
        k = k or self.cfg["retrieval"]["top_k"]
        allowed = self._filter(company, fiscal_year)
        pool = k * 4 if self.mode == "hybrid_rerank" else k * 2
        rankings = []

        if self.mode in {"bm25", "hybrid", "hybrid_rerank"}:
            if self._bm25 is None:
                from finsight.retrieval.bm25 import BM25Index
                self._bm25 = BM25Index(list(self.chunks.values()))
            rankings.append([cid for cid, _ in self._bm25.search(query, pool, allowed)])

        if self.mode in {"vector", "hybrid", "hybrid_rerank"}:
            if self._vector is None:
                from finsight.retrieval.vector import VectorIndex
                self._vector = VectorIndex(self.cfg)
            where = {}
            if company:
                where["company"] = company.upper()
            if fiscal_year:
                where["fiscal_year"] = fiscal_year.upper()
            if len(where) > 1:
                where = {"$and": [{key: v} for key, v in where.items()]}
            rankings.append([cid for cid, _ in self._vector.search(query, pool, where)])

        ids = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else rankings[0]

        if self.mode == "hybrid_rerank" and ids:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self.cfg["retrieval"]["reranker_model"])
            scores = self._reranker.predict([(query, self.chunks[c]["text"]) for c in ids])
            ids = [c for _, c in sorted(zip(scores, ids), reverse=True)]

        return [self.chunks[c] for c in ids[:k]]
