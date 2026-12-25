"""Extract page text from annual-report PDFs and tag each page with a section."""
from __future__ import annotations

import re
from pathlib import Path

SECTION_PATTERNS = {
    "management_discussion": r"management discussion|md&a|management's discussion",
    "risk_factors": r"risk factors|risk management|principal risks",
    "balance_sheet": r"balance sheet|statement of financial position",
    "profit_and_loss": r"statement of profit and loss|income statement|statement of operations",
    "cash_flow": r"cash flow statement|statement of cash flows",
    "notes": r"notes to (the )?(standalone |consolidated )?financial statements",
    "directors_report": r"directors'? report|board'?s report",
    "corporate_governance": r"corporate governance",
}


def detect_section(text: str, previous: str = "other") -> str:
    """Guess the section from the first lines of a page; otherwise keep the previous one."""
    head = text[:400].lower()
    for name, pattern in SECTION_PATTERNS.items():
        if re.search(pattern, head):
            return name
    return previous


def parse_pdf(path: str | Path) -> list[dict]:
    """Return one dict per page: {page, section, text}. Pages are 1-indexed."""
    import fitz  # PyMuPDF

    pages, section = [], "other"
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, 1):
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text).strip()
            if not text:
                continue
            section = detect_section(text, section)
            pages.append({"page": i, "section": section, "text": text})
    return pages
