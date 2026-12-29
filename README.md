# Agentic RAG & SQL Research Assistant

[![CI - Lint & Docker Build](https://github.com/adwait1544/agentic-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/adwait1544/agentic-rag-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAGAS](https://img.shields.io/badge/Eval-RAGAS%200.4-6E56CF)

An end-to-end **Agentic AI & LLMOps** assistant built with **LangGraph** that routes questions dynamically between unstructured PDF documents and structured SQL databases—featuring two-stage **Hybrid Search + Cross-Encoder Reranking**, a **self-correcting query-rewrite loop**, automated **RAGAS 0.4** benchmarking, a **FastAPI** REST backend, and an interactive **Streamlit** UI.

---

## Why This Project?

Single-stage vector-only RAG pipelines often struggle with exact technical identifiers, structured aggregations, and weak initial retrievals. This assistant addresses those limitations with a modular, evaluable architecture:

- **Unstructured Documents (PDF):** Combines **ChromaDB** semantic search (60% weight) with **BM25** lexical search (40% weight) via **Reciprocal Rank Fusion (RRF)**, reranks top candidates using a local **Cross-Encoder**, and grades retrieved passages before generation—rewriting weak queries once automatically.
- **Structured Metrics (SQLite):** Routes numerical/table questions to a **Text-to-SQL** tool backed by a read-only `SELECT` guard over a sample `quarterly_metrics` table.
- **Quantified Retrieval Quality:** Uses a checkpointed **RAGAS 0.4** benchmark CLI (`--mode`, `--resume`) to measure retrieval and generation changes systematically rather than relying on ad-hoc spot checks.

---

## Architecture

```mermaid
flowchart TD
    U[User Question] --> R{Router Node<br/>Gemini}
    R -->|Structured metrics| SQL[SQL Node<br/>Read-only SQLite]
    R -->|Document knowledge| RAG[RAG Node<br/>Vector + BM25 RRF + Cross-Encoder]
    RAG --> G{Context Grader<br/>Relevant?}
    G -->|Yes or max retries reached| GEN[Generate Node<br/>Grounded Answer + Citations]
    G -->|No - 1st attempt| RW[Query Rewrite Node]
    RW --> RAG
    SQL --> GEN
    GEN --> OUT[Final Answer + Trace + Latency]
```

> **UI Preview:** Add a screenshot of the Streamlit app with **View Agent Trace & Retrieved Context** expanded (e.g., upload to `docs/screenshot.png` and embed with `![Streamlit UI](docs/screenshot.png)`).

<img width="1912" height="960" alt="image" src="https://github.com/user-attachments/assets/90c53c02-2f75-4f73-98d3-c399a9d32dab" />

---

## Key Features

- **Autonomous Routing (`src/agent.py`):** LangGraph state machine (`AgentState`) classifies each prompt as either `sql` or `rag` and passes execution down the matching branch.
- **Two-Stage Hybrid Retrieval + Reranking (`src/retriever.py`):**
  - Dense semantic retrieval via ChromaDB (`all-MiniLM-L6-v2`, `k = 10`, weight `0.6`)
  - Sparse keyword retrieval via `BM25Retriever` (`k = 10`, weight `0.4`)
  - Fused using **Reciprocal Rank Fusion** (`c = 60`), then reranked from the top `candidate_k = 10` fused chunks down to `top_k = 4` using **`cross-encoder/ms-marco-MiniLM-L-6-v2`** locally on CPU (zero API cost).
- **Self-Correction Loop:** `grade_context_node` evaluates whether retrieved context (up to 2,000 chars) can help answer the question. If graded weak on the first try (`retries < 1`), `rewrite_query_node` reformulates the query and re-runs retrieval once before generation.
- **Read-Only SQL Safety Guard:** `sql_node` generates SQLite queries against `quarterly_metrics` and blocks statements that do not start with `SELECT`.
- **Checkpointed RAGAS 0.4 Evaluation (`src/evaluate.py`):** Evaluates **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall** using Gemini as judge (via Google's OpenAI-compatible endpoint) and local HuggingFace embeddings (`all-MiniLM-L6-v2`). Includes per-question CSV checkpointing, transient `429`/`503` retries, clean stopping on daily quota limits, and `--resume` support.
- **Full-Stack Interface & API:**
  - **Streamlit (`app.py`):** Interactive chat interface displaying step-by-step agent routing traces, latency, expandable source context, and the `eval_summary.csv` benchmark table in the sidebar.
  - **FastAPI (`api.py`):** Production-style REST service (`GET /health`, `POST /ask`) with Pydantic request/response schemas, interactive Swagger UI (`/docs`), and millisecond latency tracking.
- **Cloud-Verified Packaging & CI:** Includes a `Dockerfile`, `.dockerignore`, and a GitHub Actions workflow (`.github/workflows/ci.yml`) that runs Python syntax checks (`py_compile`) and builds the Docker image on pushes and PRs to `main`.

---

## RAGAS Evaluation Results

Benchmarked on an **8-question technical paper test set** derived from *Audio Forgery Detection Using LFCC and Deep Neural Networks* (`IJFMR260377257`, 19 pages) at `top_k = 4`, comparing **Vector-Only (Baseline)**, **Hybrid (Vector + BM25 via RRF)**, and **Hybrid + Cross-Encoder Reranker** (`candidate_k = 10` → `top_k = 4` using `cross-encoder/ms-marco-MiniLM-L-6-v2`):

| Metric | Base (Vector) | Hybrid (RRF) | Rerank (RRF + CE) | Total Δ (Base → Rerank) |
| :--- | :---: | :---: | :---: | :---: |
| **Faithfulness** | `0.771` | **`0.988`** | `0.904` | **+17.3%** |
| **Answer Relevancy** | `0.726` | **`0.791`** | `0.753` | **+3.7%** |
| **Context Precision** | `0.156` | `0.250` | **`0.281`** | **+80.1%** |
| **Context Recall** | `0.417` | `0.458` | **`0.521`** | **+24.9%** |

> *Evaluation note: Sample size is 8 questions, so run-to-run LLM-judge variance noticeably affects averages—an earlier baseline run on the same dataset recorded `0.281` Context Precision and `0.825` Faithfulness (`0.417` Context Recall). Compared directly against Hybrid, adding the Cross-Encoder reranker improved Context Precision by **+12.4%** (`0.250` → `0.281`) and Context Recall by **+13.8%** (`0.458` → `0.521`), while trading off slight dips in Faithfulness (-8.5%) and Answer Relevancy (-4.8%).*

### Analysis & Iteration
- **Consistent Retrieval Progression:** Both retrieval metrics improved at every stage—**Context Recall** climbed `0.417` → `0.458` → **`0.521`** (**+24.9%** vs. Baseline) and **Context Precision** climbed `0.156` → `0.250` → **`0.281`** (**+12.4%** vs. Hybrid, **+80.1%** vs. Baseline)—validating two-stage retrieval (`candidate_k = 10` → Cross-Encoder rerank → `top_k = 4`).
- **Generation Trade-Off:** Hybrid peaked on **Faithfulness (`0.988`)** and **Answer Relevancy (`0.791`)**, while Rerank remained above Baseline on both (**+17.3%** and **+3.7%**). On an 8-question benchmark, retrieving extra relevant passages can introduce minor LLM-judge variance or stricter grounding deductions on a single answer.
- **Remaining Precision Bottlenecks:** Repeated journal headers/footers across pages, multi-section questions competing for 4 chunks (`chunk_size = 1000`), and PDF text extraction quirks (e.g., `audi` instead of `audio`) still cap precision near `0.28`—motivating layout-aware PDF parsing and a larger 15–25 question eval set.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Orchestration & LLM** | Python 3.11, LangGraph, LangChain, Gemini (`models/gemini-3.5-flash-lite`) |
| **Embeddings & Reranking** | `sentence-transformers` (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| **Retrieval & Parsing** | ChromaDB, `rank-bm25`, `pypdf` |
| **Structured Database** | SQLite (`company_data.db` → `quarterly_metrics`) |
| **Evaluation (LLMOps)** | RAGAS 0.4 (`ragas.metrics.collections`), OpenAI-compatible client, Pandas |
| **API & UI** | FastAPI, Uvicorn, Streamlit |
| **Packaging & CI** | Docker, `.dockerignore`, GitHub Actions |

---

## Project Structure

```text
agentic-rag-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml             # Python syntax check & Docker build CI
├── src/
│   ├── __init__.py
│   ├── ingestion.py           # Loads PDFs from data/, chunks & builds chroma_db/
│   ├── retriever.py           # Hybrid Vector + BM25 (RRF) + Cross-Encoder reranker
│   ├── create_db.py           # Seeds sample SQLite database (quarterly_metrics)
│   ├── agent.py               # LangGraph router, RAG/SQL nodes, grader & rewrite loop
│   └── evaluate.py            # Checkpointed RAGAS 0.4 benchmark CLI (--mode, --resume)
├── app.py                     # Streamlit chat UI with live trace & benchmark sidebar
├── api.py                     # FastAPI REST API (/health, /ask)
├── Dockerfile                 # Container image definition (exposes 8501 & 8000)
├── .dockerignore
├── .gitignore                 # Excludes .env, venv/, data/, DBs & raw eval outputs
├── eval_summary.csv           # Aggregate benchmark table shown in UI sidebar
└── requirements.txt
```

---

## Quick Start (Local)

### 1. Clone & set up environment
```bash
git clone [https://github.com/adwait1544/agentic-rag-pipeline.git](https://github.com/adwait1544/agentic-rag-pipeline.git)
cd agentic-rag-pipeline
python -m venv venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure API key
Create a `.env` file in the project root with your Gemini API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
# Optional: override RAGAS judge model
# EVAL_MODEL=gemini-3.5-flash-lite
```

### 3. Prepare data (PDF index + sample SQLite DB)
Create a `data/` folder, place one or more text-based `.pdf` files inside it, then run:
```bash
python src/ingestion.py
python src/create_db.py
```
*Sample SQLite schema (`quarterly_metrics`):* `id`, `quarter`, `department`, `revenue_usd`, `expenses_usd`, `headcount` (seeded with 6 rows spanning `Q1 2026`–`Q3 2026` for `AI Research` and `Cloud Infra`).

*(First run downloads `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` locally from Hugging Face once.)*

### 4. Test the reranker locally (0 API calls)
```bash
python src/retriever.py
```
Displays the top retrieved pages **before** and **after** Cross-Encoder reranking on CPU.

### 5. Run the Streamlit UI
```bash
streamlit run app.py
```
Open **`http://localhost:8501`**.

### 6. Run the FastAPI backend
```bash
uvicorn api:app --reload
```
Open **`http://127.0.0.1:8000/docs`** for Swagger UI documentation.

---

## API Reference

### `GET /health`
```json
{ "status": "ok" }
```

### `POST /ask`
**Request:**
```json
{
  "question": "What was the total revenue for AI Research across all quarters?"
}
```

**Response (`QueryResponse`):**
```json
{
  "question": "What was the total revenue for AI Research across all quarters?",
  "route": "sql",
  "answer": "Based on the provided context, the total revenue for AI Research across all quarters was $1,820,000.",
  "context": "SQL Query: SELECT SUM(revenue_usd) FROM quarterly_metrics WHERE department = 'AI Research'\nColumns: ['SUM(revenue_usd)']\nRows: [(1820000,)]",
  "retries": 0,
  "latency_ms": 2855
}
```

---

## Running RAGAS Evaluation

Create an `eval_dataset.json` file in the project root containing question/reference pairs grounded in your PDF:
```json
[
  {
    "question": "Your factual question from the PDF?",
    "reference": "Verified ground-truth answer from the PDF."
  }
]
```

Run the benchmark CLI:
```bash
# Default: run only the Cross-Encoder reranker mode with checkpointing
python -m src.evaluate --mode hybrid_rerank --resume

# Run a specific mode: baseline | hybrid | hybrid_rerank | all
python -m src.evaluate --mode all

# Rebuild eval_summary.csv from saved CSVs (0 API calls)
python -m src.evaluate --mode summary-only
```

---

## Swapping Your Own PDFs

1. Stop any running `streamlit` or `uvicorn` server (`Ctrl + C`).
2. Replace the PDF(s) in `data/` (use text-based PDFs with selectable text; scanned image PDFs require OCR).
3. Rebuild the vector index: `python src/ingestion.py` (clears old `chroma_db/` before indexing).
4. Restart `streamlit run app.py` or `uvicorn api:app --reload` so both ChromaDB and BM25 reload.
5. *(Optional)* Update `eval_dataset.json` and re-run `python -m src.evaluate` to refresh `eval_summary.csv`.

---

## Docker

Build and run with local volumes mounted so secrets and databases stay outside the image:
```bash
docker build -t agentic-rag .
docker run -p 8501:8501 --env-file .env \
  -v "${PWD}/chroma_db:/app/chroma_db" \
  -v "${PWD}/company_data.db:/app/company_data.db" \
  agentic-rag
```

---

## Privacy & Security

- `.gitignore` excludes `.env`, `venv/`, `data/`, `chroma_db/`, `company_data.db`, `eval_dataset.json`, and raw per-question `eval_results_*.csv` files.
- Only application code, container/CI files, and aggregate summary metrics (`eval_summary.csv`) are tracked in Git.
- Text-to-SQL execution checks that generated queries start with `SELECT`.

---

## Roadmap

- [x] Complete the 3-way RAGAS benchmark (`baseline` vs. `hybrid` vs. `hybrid_rerank`).
- [ ] Expand `eval_dataset.json` from 8 to 15–25 questions to reduce evaluation variance.
- [ ] Switch Docker installs to CPU-only PyTorch wheels for smaller images and faster CI builds.
- [ ] Migrate from `langchain_community.vectorstores.Chroma` to `langchain-chroma`.
- [ ] Strengthen SQL validation beyond prefix checks (e.g., read-only SQLite URI mode + single-statement parsing).
- [ ] Add `.txt` / `.docx` ingestion and layout-aware PDF parsing for complex tables.
- [ ] Add automated unit tests for RRF fusion, reranking, and SQL guardrails.
- [ ] Explore PostgreSQL (`pgvector`) for unified relational and vector storage.

---

## Author

**Adwait Sonawane** — [github.com/adwait1544](https://github.com/adwait1544)
