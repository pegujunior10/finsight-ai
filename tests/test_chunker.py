from finsight.ingest.chunker import chunk_pages, chunk_text
from finsight.ingest.pdf_parser import detect_section


def test_chunks_respect_size_and_keep_all_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 50 for i in range(20))
    chunks = chunk_text(text, size=600, overlap=100)
    assert all(len(c) <= 600 for c in chunks)
    assert all(f"Paragraph {i} " in "".join(chunks) for i in range(20))


def test_chunk_metadata():
    pages = [{"page": 7, "section": "risk_factors", "text": "Currency risk is material."}]
    meta = {"company": "TCS", "fiscal_year": "FY24", "doc": "ar"}
    [c] = chunk_pages(pages, meta, 1200, 200)
    assert c["page"] == 7 and c["section"] == "risk_factors" and c["id"] == "TCS_FY24_ar_p7_0"


def test_section_detection():
    assert detect_section("Statement of Profit and Loss for the year ended") == "profit_and_loss"
    assert detect_section("continued text", previous="notes") == "notes"
