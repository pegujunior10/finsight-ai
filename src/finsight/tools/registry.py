"""Tool definitions sent to Claude, and the dispatcher that runs them."""
from __future__ import annotations

import json

from finsight.tools import finance_tools as ft

NULLABLE_STR = {"type": ["string", "null"]}

SEARCH_TOOL = {
    "name": "search_filings",
    "description": (
        "Search the indexed annual reports and filings. Returns passages with company, fiscal year, "
        "page and section. Use it for any qualitative fact (strategy, risks, segments, management "
        "commentary) and to find where a number is reported. Pass company and fiscal_year when the "
        "question names them; otherwise null."),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words."},
            "company": {**NULLABLE_STR, "description": "Company code, e.g. TCS, INFY."},
            "fiscal_year": {**NULLABLE_STR, "description": "Fiscal year label, e.g. FY24."},
        },
        "required": ["query", "company", "fiscal_year"],
        "additionalProperties": False,
    },
    "strict": True,
}

FINANCE_TOOLS = [
    {
        "name": "get_financials",
        "description": (
            "Look up a verified figure (revenue, net profit, total debt, EPS, operating profit, etc.) "
            "from the structured financials table. Prefer this over reading numbers out of passages."),
        "input_schema": {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "metric": {"type": "string", "description": "Metric name or part of it, e.g. 'revenue'."},
                "fiscal_year": {**NULLABLE_STR, "description": "e.g. FY24, or null for all years."},
            },
            "required": ["company", "metric", "fiscal_year"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression exactly, e.g. '(25000 - 22000) / 22000 * 100'. "
            "Use it for every ratio, growth rate, margin or sum. Plain numbers only: no variable names, "
            "units or thousands separators (write 240893, not 2,40,893)."),
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_stock_price",
        "description": "Closing stock price on or just before a date. Indian NSE tickers end in .NS (TCS.NS).",
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["ticker", "date"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_risk_score",
        "description": (
            "Score a loan applicant's default risk with the FinGuard model. Returns probability, "
            "decision and the top reasons. Pass the applicant's features as a flat object, e.g. "
            "{\"AMT_INCOME_TOTAL\": 450000, \"AMT_CREDIT\": 900000, \"DEBT_TO_INCOME\": 2.0}."),
        "input_schema": {
            "type": "object",
            "properties": {"features": {"type": "object", "description": "Feature name -> number."}},
            "required": ["features"],
        },
    },
]


def tool_definitions(retrieval_mode: str, tools_enabled: bool) -> list[dict]:
    """Tool list for one ablation setting."""
    tools = [] if retrieval_mode == "none" else [SEARCH_TOOL]
    return tools + (FINANCE_TOOLS if tools_enabled else [])


def run_tool(name: str, args: dict, retrieval_mode: str) -> tuple[str, bool]:
    """Run a tool; return (JSON string result, is_error)."""
    try:
        if name == "search_filings":
            out = ft.search_filings(args["query"], args.get("company"), args.get("fiscal_year"), retrieval_mode)
        elif name == "get_financials":
            out = ft.get_financials(args["company"], args["metric"], args.get("fiscal_year"))
        elif name == "calculate":
            out = ft.calculate(args["expression"])
        elif name == "get_stock_price":
            out = ft.get_stock_price(args["ticker"], args["date"])
        elif name == "get_risk_score":
            out = ft.get_risk_score(args.get("features", {}))
        else:
            return json.dumps({"error": f"unknown tool {name}"}), True
    except Exception as e:  # report tool failures to the model instead of crashing
        return json.dumps({"error": f"{type(e).__name__}: {e}"}), True
    return json.dumps(out, ensure_ascii=False, default=str), "error" in out
