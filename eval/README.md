# Evaluation set

`questions.jsonl` holds one question per line. The five lines there are templates: replace them
with at least 100 real questions, written and answered by you from the reports.

| Field | Meaning |
| --- | --- |
| `type` | `single_fact`, `calculation`, `comparison`, `qualitative`, `not_in_documents` |
| `answer` | Reference answer in words |
| `answer_number` | The key number, for automatic scoring (within 1%), or `null` |
| `source_pages` | PDF page numbers (as a PDF viewer shows them, not the printed numbers) holding the answer, for retrieval and citation scoring |
| `expected_tools` | Tools a correct run should use |

Aim for roughly 30 single facts, 25 calculations, 20 comparisons, 15 qualitative questions and
10 that are not in the documents. Write the questions before you tune the system, so you
don't tune to them. Keep 20 aside as a final test set.

Qualitative answers (`answer_number: null`) are scored by hand or with an LLM judge (RAGAS).
