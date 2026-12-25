"""End-to-end check of parse -> chunk -> keyword search on a generated PDF.

The PDF is synthetic test data made in this test, not a real company report.
"""
import json

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("rank_bm25")

from finsight.ingest.chunker import chunk_pages  # noqa: E402
from finsight.ingest.pdf_parser import parse_pdf  # noqa: E402
from finsight.retrieval.hybrid import Retriever  # noqa: E402

PAGES = [
    "Board's report\n\nThe Board presents the annual report of DemoCorp (synthetic test data).",
    "Risk management\n\nCurrency risk: most revenue is earned in US dollars, so a stronger rupee reduces margins.",
    "Statement of Profit and Loss\n\nRevenue from operations 25000 crore. Net profit 5000 crore.",
]


@pytest.fixture
def sample_pdf(tmp_path):
    doc = pymupdf.open()
    for text in PAGES:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    path = tmp_path / "demo.pdf"
    doc.save(path)
    return path


def test_parse_chunk_search(sample_pdf, tmp_path):
    pages = parse_pdf(sample_pdf)
    assert [p["section"] for p in pages] == ["directors_report", "risk_factors", "profit_and_loss"]

    chunks = chunk_pages(pages, {"company": "DEMO", "fiscal_year": "FY24", "doc": "demo"}, 1200, 200)
    (tmp_path / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
    cfg = {"paths": {"processed": tmp_path}, "retrieval": {"mode": "bm25", "top_k": 1}}

    hit = Retriever(cfg).search("currency risk rupee")[0]
    assert hit["page"] == 2 and hit["section"] == "risk_factors"
    hit = Retriever(cfg).search("revenue from operations", company="DEMO", fiscal_year="FY24")[0]
    assert hit["page"] == 3
    assert Retriever(cfg).search("revenue", company="OTHER") == []


def test_sections_from_bookmarks(tmp_path):
    doc = pymupdf.open()
    for i in range(4):
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), f"Annual Report\n{i + 20}\nBody text {i}", fontsize=11)
    doc.set_toc([[1, "01_103061_TCS_Notice_2023-24_SAP", 1], [1, "05_103061_TCS_MD&A_2023-24_SAP", 2],
                 [1, "Consolidated Financial Statements", 4]])
    doc.save(tmp_path / "toc.pdf")
    pages = parse_pdf(tmp_path / "toc.pdf")
    assert [p["section"] for p in pages] == ["agm_notice", "management_discussion", "management_discussion",
                                             "consolidated_financials"]
    assert pages[1]["section_title"] == "MD&A"
    assert [p["printed_page"] for p in pages] == [20, 21, 22, 23]
