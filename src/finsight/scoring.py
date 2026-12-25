"""Scoring functions for the evaluation suite (no API calls, so they are unit-tested)."""
from __future__ import annotations

import re

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")
CITATION = re.compile(r"\[([A-Z][A-Z0-9&.\-]*)\s+(FY\d{2,4})\s+p\.?\s*(\d+)\]", re.IGNORECASE)
NOT_FOUND = re.compile(r"not found in the indexed documents|could not find|no information", re.IGNORECASE)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUMBER.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def numeric_match(answer: str, expected: float, rel_tol: float = 0.01) -> bool:
    """True if any number in the answer is within rel_tol (1%) of the expected value."""
    return any(abs(x - expected) <= rel_tol * max(abs(expected), 1e-9) for x in numbers_in(answer))


def citations_in(answer: str) -> list[tuple[str, str, int]]:
    return [(c.upper(), fy.upper(), int(p)) for c, fy, p in CITATION.findall(answer)]


def citation_precision(answer: str, gold_pages: list[int]) -> float | None:
    """Share of cited pages that are in the labelled source pages. None if nothing was cited."""
    cites = citations_in(answer)
    if not cites:
        return None
    return sum(p in gold_pages for _, _, p in cites) / len(cites)


def retrieval_recall(retrieved_pages: list[int], gold_pages: list[int]) -> float | None:
    """Share of gold pages that appeared in any search result during the run."""
    if not gold_pages:
        return None
    return sum(p in set(retrieved_pages) for p in gold_pages) / len(gold_pages)


def says_not_found(answer: str) -> bool:
    return bool(NOT_FOUND.search(answer))


def score_item(item: dict, answer: str, tool_calls: list[dict]) -> dict:
    retrieved = [r["page"] for c in tool_calls if c["name"] == "search_filings"
                 for r in c["output"].get("results", [])]
    out = {
        "retrieval_recall": retrieval_recall(retrieved, item.get("source_pages", [])),
        "citation_precision": citation_precision(answer, item.get("source_pages", [])),
        "expected_tools_used": all(t in {c["name"] for c in tool_calls} for t in item.get("expected_tools", [])),
    }
    if item["type"] == "not_in_documents":
        out["correct"] = says_not_found(answer)
    elif item.get("answer_number") is not None:
        out["correct"] = numeric_match(answer, item["answer_number"])
    else:
        out["correct"] = None  # free-text answers: grade by hand or with an LLM judge
    return out
