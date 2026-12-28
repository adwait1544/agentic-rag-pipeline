import argparse
import asyncio
import json
import os
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.agent import ask_llm, retriever

load_dotenv()

DATASET_PATH = "eval_dataset.json"
TOP_K = 4
CANDIDATE_K = 10
DELAY_BETWEEN_QUESTIONS = 8  # Seconds to stay gentle on Free Tier RPM
JUDGE_MODEL = os.getenv("EVAL_MODEL", "gemini-3.5-flash-lite")


class DailyQuotaError(RuntimeError):
    """Raised when the daily Free Tier quota is exhausted so we stop cleanly."""


def is_daily_quota_error(exc: Exception) -> bool:
    text = f"{exc} {getattr(exc, 'body', '')} {getattr(exc, 'response', '')}"
    return (
        "PerDay" in text
        or "GenerateRequestsPerDay" in text
        or "per day" in text.lower()
    )


def build_ragas_scorers():
    """Creates RAGAS 0.4 metrics using Gemini as judge + local HuggingFace embeddings."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env file!")

    gemini_client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    judge_llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=gemini_client,
        max_tokens=2048,
    )
    judge_embeddings = embedding_factory(
        "huggingface",
        model="sentence-transformers/all-MiniLM-L6-v2",
    )

    return {
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=judge_llm, embeddings=judge_embeddings
        ),
        "context_precision": ContextPrecision(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
    }


def retrieve_docs(question: str, mode: str) -> list[str]:
    """Fetches top K chunks using baseline vector-only, hybrid RRF, or hybrid + reranker."""
    if mode == "baseline":
        docs = retriever.vector_retriever.invoke(question)[:TOP_K]
    elif mode == "hybrid":
        docs = retriever.search(question, top_k=TOP_K, use_reranker=False)
    elif mode == "hybrid_rerank":
        docs = retriever.search(
            question,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            use_reranker=True,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return [doc.page_content for doc in docs]


def generate_answer(question: str, contexts: list[str]) -> str:
    """Generates a grounded answer with retries for temporary 503 errors."""
    joined = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    prompt = f"""You are a helpful AI research assistant.
Answer the user's question using ONLY the provided context below.
If the context doesn't contain the answer, say so honestly—do not make things up.

Question: {question}

Context:
{joined}"""

    for attempt in range(3):
        try:
            return ask_llm(prompt)
        except Exception as e:
            if is_daily_quota_error(e):
                raise DailyQuotaError(str(e)) from e
            err = str(e)
            if attempt < 2 and ("503" in err or "429" in err or "overloaded" in err.lower()):
                wait_s = 15 * (attempt + 1)
                print(f"    [Temporary error on generation] Waiting {wait_s}s...")
                import time
                time.sleep(wait_s)
            else:
                raise


async def safe_score(metric_name: str, coro_factory):
    """Runs a metric call, retries transient 429/503, and stops on daily quota errors."""
    for attempt in range(3):
        try:
            result = await coro_factory()
            return float(result.value)
        except Exception as e:
            if is_daily_quota_error(e):
                raise DailyQuotaError(str(e)) from e
            err = str(e)
            is_transient = (
                "429" in err
                or "503" in err
                or "RESOURCE_EXHAUSTED" in err
                or "rate" in err.lower()
                or "internalservererror" in err.lower()
            )
            if attempt < 2 and is_transient:
                wait_s = 20 * (attempt + 1)
                print(
                    f"    [Transient error on {metric_name}] Waiting {wait_s}s before retrying..."
                )
                await asyncio.sleep(wait_s)
            else:
                print(f"    [Warning] {metric_name} failed: {err[:140]}")
                return None


async def evaluate_mode(
    mode: str, dataset: list[dict], scorers: dict, resume: bool = False
) -> pd.DataFrame:
    """Evaluates one mode, saving checkpoint CSV after every single question."""
    out_file = f"eval_results_{mode}.csv"
    rows = []
    done_questions = set()

    if resume and os.path.exists(out_file):
        existing_df = pd.read_csv(out_file)
        rows = existing_df.to_dict(orient="records")
        done_questions = {r["question"] for r in rows}
        print(f"Resuming '{mode}' — skipping {len(done_questions)} already-saved question(s).")

    print(f"\n{'=' * 60}")
    print(f"Evaluating mode: {mode.upper()} (Judge: {JUDGE_MODEL})")
    print(f"{'=' * 60}")

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        reference = item["reference"]
        if question in done_questions:
            continue

        print(f"\n[{idx}/{len(dataset)}] Q: {question}")
        contexts = retrieve_docs(question, mode)

        if not contexts:
            row = {
                "question": question,
                "reference": reference,
                "answer": "",
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
            }
        else:
            try:
                answer = generate_answer(question, contexts)
                f_score = await safe_score(
                    "faithfulness",
                    lambda: scorers["faithfulness"].ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    ),
                )
                r_score = await safe_score(
                    "answer_relevancy",
                    lambda: scorers["answer_relevancy"].ascore(
                        user_input=question,
                        response=answer,
                    ),
                )
                cp_score = await safe_score(
                    "context_precision",
                    lambda: scorers["context_precision"].ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    ),
                )
                cr_score = await safe_score(
                    "context_recall",
                    lambda: scorers["context_recall"].ascore(
                        user_input=question,
                        retrieved_contexts=contexts,
                        reference=reference,
                    ),
                )
            except DailyQuotaError:
                pd.DataFrame(rows).to_csv(out_file, index=False)
                print(
                    f"\n[STOPPED] Daily quota exhausted! Saved {len(rows)} completed "
                    f"question(s) to '{out_file}'. Re-run later with --resume."
                )
                raise

            print(
                f"    Scores -> Faith: {f_score}, Relevancy: {r_score}, "
                f"Precision: {cp_score}, Recall: {cr_score}"
            )
            row = {
                "question": question,
                "reference": reference,
                "answer": answer,
                "faithfulness": f_score,
                "answer_relevancy": r_score,
                "context_precision": cp_score,
                "context_recall": cr_score,
            }

        rows.append(row)
        # Checkpoint after every question so no progress is ever lost
        pd.DataFrame(rows).to_csv(out_file, index=False)

        if idx < len(dataset):
            await asyncio.sleep(DELAY_BETWEEN_QUESTIONS)

    df = pd.DataFrame(rows)
    print(f"\nSaved '{mode}' results ({len(df)} questions) to '{out_file}'.")
    return df


def pct_change(old, new) -> str:
    if pd.notna(old) and pd.notna(new) and old != 0:
        return f"{((new - old) / old) * 100:+.1f}%"
    return "N/A"


def build_summary():
    """Combines whichever saved mode CSVs exist on disk into eval_summary.csv."""
    modes = [
        ("baseline", "Base"),
        ("hybrid", "Hybrid"),
        ("hybrid_rerank", "Rerank"),
    ]
    dfs = {}
    for key, label in modes:
        path = f"eval_results_{key}.csv"
        if os.path.exists(path):
            dfs[label] = pd.read_csv(path)

    if not dfs:
        print("No eval_results_*.csv files found yet.")
        return

    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    summary_rows = []
    for m in metrics:
        row = {"Metric": m}
        for _, label in modes:
            if label in dfs:
                avg = dfs[label][m].dropna().mean()
                row[label] = round(avg, 3) if pd.notna(avg) else None
            else:
                row[label] = None
        if "Base" in dfs and "Rerank" in dfs:
            row["Total Δ"] = pct_change(row["Base"], row["Rerank"])
        elif "Base" in dfs and "Hybrid" in dfs:
            row["Total Δ"] = pct_change(row["Base"], row["Hybrid"])
        else:
            row["Total Δ"] = "N/A"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("eval_summary.csv", index=False)

    print("\n" + "=" * 68)
    print("3-WAY BENCHMARK: BASELINE vs. HYBRID vs. HYBRID + RERANKER")
    print("=" * 68)
    print(summary_df.to_string(index=False))
    print("\nSaved summary table to 'eval_summary.csv'.")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["baseline", "hybrid", "hybrid_rerank", "all", "summary-only"],
        default="hybrid_rerank",
        help="Which retriever mode to evaluate (default: hybrid_rerank).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip questions already saved in eval_results_<mode>.csv.",
    )
    args = parser.parse_args()

    if args.mode == "summary-only":
        build_summary()
        return

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"'{DATASET_PATH}' not found. Create it first in your project root."
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    scorers = build_ragas_scorers()
    modes_to_run = (
        ["baseline", "hybrid", "hybrid_rerank"]
        if args.mode == "all"
        else [args.mode]
    )

    try:
        for mode in modes_to_run:
            await evaluate_mode(mode, dataset, scorers, resume=args.resume)
    except DailyQuotaError:
        pass

    build_summary()


if __name__ == "__main__":
    asyncio.run(main())