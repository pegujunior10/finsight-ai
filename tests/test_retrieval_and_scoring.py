from finsight.retrieval.hybrid import reciprocal_rank_fusion
from finsight.scoring import citations_in, numeric_match, retrieval_recall, score_item


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert set(fused[:2]) == {"a", "b"} and fused[-1] in {"c", "d"}


def test_numeric_match_within_one_percent():
    assert numeric_match("Revenue was INR 2,40,893 crore", 240893)
    assert numeric_match("Margin of 24.6%", 24.7)
    assert not numeric_match("Margin of 20%", 24.7)


def test_citations_and_recall():
    ans = "Revenue rose 6.8% [TCS FY24 p.45], margin 24.6% [TCS FY24 p.46]."
    assert citations_in(ans) == [("TCS", "FY24", 45), ("TCS", "FY24", 46)]
    assert retrieval_recall([45, 10], [45, 46]) == 0.5


def test_score_not_in_documents():
    item = {"type": "not_in_documents", "source_pages": [], "expected_tools": ["search_filings"]}
    calls = [{"name": "search_filings", "output": {"results": []}}]
    s = score_item(item, "Not found in the indexed documents.", calls)
    assert s["correct"] is True and s["expected_tools_used"] is True
