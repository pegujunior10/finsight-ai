"""Split page text into overlapping chunks that keep their page and section."""
from __future__ import annotations


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Split on paragraph breaks where possible, so chunks rarely cut a sentence."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()] or [text]
    chunks, current = [], ""
    for para in paragraphs:
        while len(para) > size:  # a single huge paragraph: hard split
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:size])
            para = para[size - overlap:]
        if len(current) + len(para) + 2 <= size:
            current = f"{current}\n\n{para}" if current else para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[dict], meta: dict, size: int, overlap: int) -> list[dict]:
    out = []
    for p in pages:
        for j, chunk in enumerate(chunk_text(p["text"], size, overlap)):
            cid = f"{meta['company']}_{meta['fiscal_year']}_{meta['doc']}_p{p['page']}_{j}"
            out.append({"id": cid, **meta, "page": p["page"], "printed_page": p.get("printed_page"),
                        "section": p["section"], "section_title": p.get("section_title"), "text": chunk})
    return out
