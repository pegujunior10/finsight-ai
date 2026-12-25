# FinSight AI: financial report analyst assistant

Capstone 2 of 2 (Applied AI and Data Intelligence). FinSight AI answers questions about company
annual reports. It cites the page each fact comes from and computes every ratio with a tool,
so it never guesses a number.

## Architecture

```
PDFs in data/raw/<COMPANY>/<FY>/ → ingest/ (PyMuPDF, chunking) → chunks.jsonl + Chroma index
data/financials.csv (figures you verified by hand) ─────────────┐
                                                                ↓
Streamlit chat → agent/agent.py (Gemini + tools) → search_filings · get_financials · calculate
                                                   get_stock_price · get_risk_score (FinGuard API)
                         ↓
               eval/run_eval.py → accuracy, recall, citations, latency, cost
```

The agent uses the Gemini API (google-genai SDK, `gemini-3.8-flash` by default) with a
tool-calling loop written out in `src/finsight/agent/agent.py`. Automatic function calling is
switched off, so every tool call is run, timed and logged by our own code for the evaluation.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest                                  # unit tests need no API key and no data
copy .env.example .env
```

**Gemini API key.** Create one at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
and paste it into `.env` as `GEMINI_API_KEY=...`. The free tier has per-minute and per-day request
limits; one question can take several requests (one per tool-call round). On the free tier
Google may use what you send to improve its products, which is fine for public annual reports.
Check which models your key can use, then set `llm.model` in `configs/config.yaml`:

```powershell
python -m finsight.agent.list_models
```

## Add documents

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
