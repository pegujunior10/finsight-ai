"""Download recent 10-K filings from SEC EDGAR (only if source: edgar).

SEC asks automated clients to identify themselves: set SEC_USER_AGENT in .env to
"Your Name your-email@example.com". Indian annual reports (NSE/BSE) are downloaded
by hand from each company's investor-relations page.

Usage:  python -m finsight.ingest.download_edgar AAPL MSFT --years 3
"""
from __future__ import annotations

import argparse
import os
import time

import requests

from finsight.config import load_config

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--years", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config()
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("Set SEC_USER_AGENT in .env first.")
    headers = {"User-Agent": ua}
    cik_map = {v["ticker"]: str(v["cik_str"]).zfill(10)
               for v in requests.get(TICKERS_URL, headers=headers, timeout=30).json().values()}

    for ticker in args.tickers:
        cik = cik_map[ticker.upper()]
        sub = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=headers, timeout=30).json()
        recent = sub["filings"]["recent"]
        got = 0
        for form, acc, doc, date in zip(recent["form"], recent["accessionNumber"],
                                        recent["primaryDocument"], recent["filingDate"]):
            if form != "10-K" or got >= args.years:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
            folder = cfg["paths"]["raw"] / ticker.upper() / f"FY{date[2:4]}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / doc).write_bytes(requests.get(url, headers=headers, timeout=60).content)
            print(f"{ticker} {date}: {doc}  (convert .htm to PDF, or extend pdf_parser for HTML)")
            got += 1
            time.sleep(0.2)  # SEC limit: 10 requests per second


if __name__ == "__main__":
    main()
