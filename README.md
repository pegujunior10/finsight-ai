# FinSight AI: financial report analyst assistant

Capstone 2 of 2 (Applied AI and Data Intelligence). FinSight AI answers questions about company
annual reports. It cites the page each fact comes from and computes every ratio with a tool,
so it never guesses a number.

## Architecture

```
PDFs in data/raw/<COMPANY>/<FY>/ → ingest/ (PyMuPDF, chunking) → chunks.jsonl + Chroma index
data/financials.csv (figures you verified by hand) ─────────────┐
                                                                ↓
Streamlit chat → agent/agent.py (Claude + tools) → search_filings · get_financials · calculate
                                                   get_stock_price · get_risk_score (FinGuard API)
                         ↓
               eval/run_eval.py → accuracy, recall, citations, latency, cost
```

The agent uses the Claude Messages API (`claude-opus-5-5`) with a tool-calling loop written out
in `src/finsight/agent/agent.py`. It sends `fallbacks="default"`, so if a safety classifier ever
declines a request the API retries it on a fallback model.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest                                  # unit tests need no API key and no data
copy .env.example .env
```

**Claude API access.** Run `ant auth login` (browser sign-in to a Claude Console account), or put
an API key from console.anthropic.com in `.env` as `ANTHROPIC_API_KEY`. API calls are billed
to that Console account. Each question costs a few cents; `eval/run_eval.py` prints the cost.

## Add documents

> **Page numbers.** Citations such as `[INFY FY24 p.122]` use the PDF page, the number a PDF
> viewer shows, so a reader can jump straight to it. Some reports print different numbers on
> the page (Infosys FY24 is offset by 27: PDF p.122 is printed page 149). Each chunk stores
> both, as `page` and `printed_page`. Sections come from the PDF's bookmarks when it has them.
> After changing section rules, `python -m finsight.ingest.build_index --labels-only` re-labels
> the index without re-embedding.

1. Download annual reports (PDF) from each company's investor-relations page, or from NSE/BSE.
2. Save them as `data/raw/TCS/FY24/annual_report.pdf` (company code, then fiscal year).
3. Build the indexes:

```powershell
python -m finsight.ingest.build_index
python -m finsight.ingest.extract_tables     # then copy verified figures into data/financials.csv
```

For US companies set `source: edgar` in `configs/config.yaml` and use
`python -m finsight.ingest.download_edgar AAPL MSFT` (set `SEC_USER_AGENT` in `.env` first).

## Run

```powershell
python -m finsight.agent.agent "What was TCS's net profit margin in FY24?"
streamlit run app/streamlit_app.py
python eval/run_eval.py --limit 5            # small, cheap run first
python eval/run_eval.py --all-ablations      # the six-setup ablation study
```

For the `get_risk_score` tool, start FinGuard's API (`uvicorn finguard.api.main:app --port 8000`).

## Project layout

| Path | What it holds |
| --- | --- |
| `configs/config.yaml` | Companies, model, effort, retrieval mode, prices |
| `src/finsight/ingest/` | PDF parsing, section tagging, chunking, table extraction, EDGAR download |
| `src/finsight/retrieval/` | BM25, vector (Chroma), hybrid fusion, reranking |
| `src/finsight/tools/` | Tool definitions and implementations, safe calculator |
| `src/finsight/agent/` | System prompt and the tool-calling loop |
| `src/finsight/sentiment/` | FinBERT transcript sentiment (`requirements-extra.txt`) |
| `src/finsight/scoring.py` | Evaluation metrics |
| `eval/` | Question set, runner, results |
| `app/` | Streamlit chat interface |

## Results

Fill this in from `eval/results/*/summary.json`.

| Setup | Accuracy | Retrieval recall | Citation precision | p50 latency | Cost/query |
| --- | --- | --- | --- | --- | --- |
| No retrieval | | | | | |
| BM25 | | | | | |
| Vector | | | | | |
| Hybrid | | | | | |
| Hybrid + rerank | | | | | |
| Hybrid + rerank + tools | | | | | |

## Milestones

- [ ] Weeks 1–2: reports collected, parser working, 100-question test set written
- [ ] Weeks 3–4: BM25 and vector baselines, first evaluation
- [ ] Weeks 5–6: hybrid search, reranker, table extraction
- [ ] Weeks 7–8: agent tools, guardrails
- [ ] Weeks 9–10: chat UI, FinBERT, FinGuard integration
- [ ] Weeks 11–12: ablation results, report, demo video
