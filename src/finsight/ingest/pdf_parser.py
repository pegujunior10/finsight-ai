"""Extract page text from annual-report PDFs and tag each page with a section.

Sections come from the PDF's bookmarks (table of contents) when it has them, which is
far more reliable than guessing from page text. Pages keep two numbers: `page` is the
PDF page (what a PDF viewer shows, used in citations) and `printed_page` is the number
printed on the page, when one can be found (they differ in some reports).
"""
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
    head = text[:200].lower()
    for name, pattern in SECTION_PATTERNS.items():
        if re.search(pattern, head):
            return name
    return previous


TITLE_SECTIONS = [  # checked in order against the cleaned bookmark title
    ("consolidated_financials", r"consolidated"),
    ("standalone_financials", r"standalone"),
    ("management_discussion", r"md&a|management.?s discussion"),
    ("directors_report", r"directors|board.?s report"),
    ("corporate_governance", r"cg report|corporate governance|stakeholders"),
    ("risk_management", r"risk"),
    ("sustainability", r"brsr|business responsibility|sustain"),
    ("csr", r"\bcsr\b|social responsibility"),
    ("agm_notice", r"notice|annual general meeting"),
    ("overview", r"colour pages|^integrated annual report|^infosys ir"),
]


def clean_title(title: str) -> str:
    """'05_103061_TCS_MD&A_2023-24_SAP' -> 'MD&A'."""
    t = re.sub(r"^\d+_(\d+_)?(TCS[_ ])?", "", title)
    t = re.sub(r"[_ ]?(20\d\d-\d\d|SAP|R\d+)(?=[_\s]|$)", "", t)
    return re.sub(r"[_\s]+", " ", t).replace("\ufffd", "'").strip()


def section_from_title(title: str) -> str:
    low = title.lower()
    for name, pattern in TITLE_SECTIONS:
        if re.search(pattern, low):
            return name
    return re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "other"


def page_titles(toc: list, n_pages: int) -> list[str | None]:
    """For each page, the title of the last bookmark that starts on or before it."""
    titles, entries = [None] * n_pages, sorted((p, i, t) for i, (_, t, p) in enumerate(toc) if p >= 1)
    for start, _, title in entries:
        for p in range(start - 1, n_pages):
            titles[p] = title
    return titles


def printed_page_number(text: str) -> int | None:
    for line in text.splitlines()[:4]:
        if re.fullmatch(r"\s*\d{1,4}\s*", line):
            return int(line)
    return None


def parse_pdf(path: str | Path) -> list[dict]:
    """Return one dict per page: {page, printed_page, section, section_title, text}."""
    import pymupdf

    pages, section = [], "other"
    with pymupdf.open(path) as doc:
        titles = page_titles(doc.get_toc(), len(doc))
        for i, page in enumerate(doc, 1):
            text = re.sub(r"[ \t]+", " ", page.get_text("text")).strip()
            if not text:
                continue
            if titles[i - 1]:
                title = clean_title(titles[i - 1])
                section = section_from_title(title)
            else:  # no bookmarks: fall back to keywords on the page
                title = None
                section = detect_section(text, section)
            pages.append({"page": i, "printed_page": printed_page_number(text),
                          "section": section, "section_title": title, "text": text})
    return pages
