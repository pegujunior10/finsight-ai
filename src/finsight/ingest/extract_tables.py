"""Pull tables from the financial-statement pages into CSVs for manual checking.

Automatic table extraction from PDFs is error-prone, so the workflow is:
  1. Run this script; it writes one CSV per table to data/processed/tables/.
  2. Check the key figures by hand and copy them into data/financials.csv
     (company, fiscal_year, metric, value, unit, source_page).
  3. The agent's get_financials tool reads only data/financials.csv.

Usage:  python -m finsight.ingest.extract_tables
"""
from __future__ import annotations

import csv

from finsight.config import load_config
from finsight.ingest.pdf_parser import SECTION_PATTERNS, detect_section

STATEMENT_SECTIONS = {"balance_sheet", "profit_and_loss", "cash_flow"}


def main() -> None:
    import pdfplumber

    cfg = load_config()
    out = cfg["paths"]["processed"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for pdf_path in sorted(cfg["paths"]["raw"].glob("*/*/*.pdf")):
        company, fy = pdf_path.parent.parent.name, pdf_path.parent.name
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if detect_section(text, "other") not in STATEMENT_SECTIONS:
                    continue
                for j, table in enumerate(page.extract_tables()):
                    name = out / f"{company}_{fy}_p{i}_t{j}.csv"
                    with open(name, "w", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerows(table)
                    print("wrote", name.name)


if __name__ == "__main__":
    main()
