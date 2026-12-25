"""Parse every PDF under data/raw/<COMPANY>/<FISCAL_YEAR>/ and build the search indexes.

Example layout:
  data/raw/TCS/FY24/annual_report.pdf
  data/raw/INFY/FY24/annual_report.pdf

Usage:  python -m finsight.ingest.build_index
        python -m finsight.ingest.build_index --labels-only   # re-label sections, no re-embedding
"""
from __future__ import annotations

import json
import sys

from finsight.config import load_config
from finsight.ingest.chunker import chunk_pages
from finsight.ingest.pdf_parser import parse_pdf


def main() -> None:
    cfg = load_config()
    raw, out_dir = cfg["paths"]["raw"], cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)
    r = cfg["retrieval"]
    chunks = []
    for pdf in sorted(raw.glob("*/*/*.pdf")):
        company, fy = pdf.parent.parent.name, pdf.parent.name
        pages = parse_pdf(pdf)
        meta = {"company": company, "fiscal_year": fy, "doc": pdf.stem}
        new = chunk_pages(pages, meta, r["chunk_chars"], r["chunk_overlap"])
        chunks.extend(new)
        print(f"{company} {fy} {pdf.name}: {len(pages)} pages, {len(new)} chunks")
    if not chunks:
        raise SystemExit(f"No PDFs found. Put them in {raw}/<COMPANY>/<FY>/*.pdf")

    path = out_dir / "chunks.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {path}")

    from finsight.retrieval.vector import VectorIndex
    if "--labels-only" in sys.argv:
        VectorIndex(cfg).update_metadata(chunks)
        print("Vector index labels updated (no re-embedding)")
    else:
        VectorIndex(cfg).build(chunks)
        print(f"Vector index built in {cfg['paths']['index']}")


if __name__ == "__main__":
    main()
