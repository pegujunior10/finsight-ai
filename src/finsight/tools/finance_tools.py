"""The tools the agent can call. Each returns a JSON-serialisable dict."""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
import requests

from finsight.config import load_config
from finsight.tools.calculator import safe_eval


@lru_cache
def _retriever(mode: str):
    from finsight.retrieval.hybrid import Retriever
    return Retriever(load_config(), mode)


def search_filings(query: str, company: str | None, fiscal_year: str | None,
                   mode: str | None = None) -> dict:
    cfg = load_config()
    hits = _retriever(mode or cfg["retrieval"]["mode"]).search(query, company, fiscal_year)
    return {"results": [{"company": h["company"], "fiscal_year": h["fiscal_year"], "page": h["page"],
                         "printed_page": h.get("printed_page"), "section": h.get("section_title") or h["section"],
                         "text": h["text"]} for h in hits]}


@lru_cache
def _financials() -> pd.DataFrame:
    return pd.read_csv(load_config()["paths"]["financials"])


def get_financials(company: str, metric: str, fiscal_year: str | None) -> dict:
    df = _financials()
    m = df[(df["company"].str.lower() == company.lower())
           & (df["metric"].str.lower().str.contains(metric.lower(), regex=False))]
    if fiscal_year:
        m = m[m["fiscal_year"].str.lower() == fiscal_year.lower()]
    if m.empty:
        known = sorted(df.loc[df["company"].str.lower() == company.lower(), "metric"].unique())
        return {"found": False, "message": "No matching figure.", "metrics_available": known[:50]}
    return {"found": True, "rows": m.to_dict(orient="records")}


def calculate(expression: str) -> dict:
    try:
        return {"expression": expression, "result": round(safe_eval(expression), 6)}
    except (ValueError, ZeroDivisionError, SyntaxError, OverflowError) as e:
        return {"error": str(e)}


def get_stock_price(ticker: str, date: str) -> dict:
    """Closing price on or just before `date` (YYYY-MM-DD). Indian tickers end in .NS (e.g. TCS.NS)."""
    import yfinance as yf

    end = pd.Timestamp(date) + pd.Timedelta(days=1)
    # auto_adjust=False: the price actually traded that day, not one adjusted for later dividends.
    hist = yf.Ticker(ticker).history(start=end - pd.Timedelta(days=10), end=end, auto_adjust=False)
    if hist.empty:
        return {"error": f"No price data for {ticker} near {date}"}
    row = hist.iloc[-1]
    return {"ticker": ticker, "date": str(hist.index[-1].date()), "close": round(float(row["Close"]), 2),
            "currency_note": "INR for .NS/.BO tickers, else USD"}


def get_risk_score(features: dict) -> dict:
    """Ask FinGuard (Capstone 1) for a credit-risk score with reasons."""
    url = os.environ.get("FINGUARD_API_URL", "http://127.0.0.1:8000")
    try:
        r = requests.post(f"{url}/score_applicant", json={"features": features}, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"error": f"FinGuard API not reachable at {url}: {e}"}
