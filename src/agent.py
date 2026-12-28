import os
import sqlite3
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from src.retriever import HybridRetriever

load_dotenv()

DB_PATH = "company_data.db"

# Initialize Gemini (Free Tier) and our Phase 1 Hybrid Retriever
llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite")
retriever = HybridRetriever()


def ask_llm(prompt: str) -> str:
    """Calls Gemini and safely returns plain text whether content is a string or a list of blocks."""
    content = llm.invoke(prompt).content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and "text" in item
                and item.get("type", "text") == "text"
            ):
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip()


# 1. Define the Agent's shared memory (State)
class AgentState(TypedDict):
    question: str
    search_query: str
    route: str
    context: str
    is_relevant: bool
    retries: int
    answer: str


# 2. Node: Decide whether to use PDFs (rag) or Database (sql)
def router_node(state: AgentState) -> dict:
    prompt = f"""You are a router for an AI assistant.
We have two data sources:
1. 'sql': A SQLite table `quarterly_metrics` with columns (quarter, department, revenue_usd, expenses_usd, headcount).
2. 'rag': Uploaded PDF documents in the knowledge base.

User question: {state["question"]}

Reply with ONLY one word: either 'sql' or 'rag'."""

    decision = ask_llm(prompt).lower()
    route = "sql" if "sql" in decision else "rag"
    print(f"[Router] Chosen tool -> {route.upper()}")
    return {"route": route, "search_query": state["question"], "retries": 0}


# 3. Node: Run Hybrid Search on PDFs
def rag_node(state: AgentState) -> dict:
    query = state["search_query"]
    print(f"[RAG] Searching PDFs for: '{query}'")
    docs = retriever.search(query, top_k=4)

    formatted_chunks = []
    for i, doc in enumerate(docs, start=1):
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "?")
        formatted_chunks.append(f"[{i}] ({source}, Page {page}): {doc.page_content}")

    return {"context": "\n\n".join(formatted_chunks)}


# 4. Node: Grade retrieved PDF context (Self-Correction check)
def grade_context_node(state: AgentState) -> dict:
    prompt = f"""Does the following context contain useful information to answer the question?
Question: {state["question"]}
Context:
{state["context"][:2000]}

Reply with ONLY 'yes' or 'no'."""

    verdict = ask_llm(prompt).lower()
    is_relevant = "yes" in verdict
    print(f"[Grader] Context relevant? -> {is_relevant}")
    return {"is_relevant": is_relevant}


# 5. Node: Rewrite the search query if the first search was weak
def rewrite_query_node(state: AgentState) -> dict:
    prompt = f"""Rewrite this search query to be clearer and more specific for document retrieval.
Original question: {state["question"]}
Return ONLY the improved search query."""

    better_query = ask_llm(prompt)
    print(f"[Self-Correction] Rewriting query to -> '{better_query}'")
    return {"search_query": better_query, "retries": state["retries"] + 1}


# 6. Node: Text-to-SQL Tool
def sql_node(state: AgentState) -> dict:
    schema = "Table: quarterly_metrics (id, quarter, department, revenue_usd, expenses_usd, headcount)"
    prompt = f"""Write a valid SQLite SELECT query to answer the user's question.
{schema}
Question: {state["question"]}

Return ONLY the raw SQL query with no markdown backticks or explanation."""

    sql_query = ask_llm(prompt)
    sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
    print(f"[SQL] Generated query -> {sql_query}")

    # Basic safety guard: only allow SELECT queries
    if not sql_query.upper().startswith("SELECT"):
        return {"context": "Error: Only SELECT queries are allowed."}

    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description]
        conn.close()
        result = f"SQL Query: {sql_query}\nColumns: {col_names}\nRows: {rows}"
    except Exception as e:
        result = f"SQL Execution Error: {e}"

    return {"context": result}


# 7. Node: Generate final grounded answer with citations
def generate_node(state: AgentState) -> dict:
    prompt = f"""You are a helpful AI research assistant.
Answer the user's question using ONLY the provided context below.
If the context came from PDFs, cite the source file and page number (e.g., [1]).
If the context doesn't contain the answer, say so honestly—do not make things up.

Question: {state["question"]}

Context:
{state["context"]}"""

    response = ask_llm(prompt)
    return {"answer": response}


# Routing helper functions
def route_after_router(state: AgentState) -> str:
    return state["route"]


def route_after_grader(state: AgentState) -> str:
    if state["is_relevant"] or state["retries"] >= 1:
        return "generate"
    return "rewrite"


# 8. Assemble the LangGraph Workflow
def build_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("grade", grade_context_node)
    workflow.add_node("rewrite", rewrite_query_node)
    workflow.add_node("sql", sql_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {"rag": "rag", "sql": "sql"},
    )
    workflow.add_edge("rag", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grader,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    workflow.add_edge("rewrite", "rag")
    workflow.add_edge("sql", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


if __name__ == "__main__":
    agent = build_agent()
    print("\nAgentic RAG Ready! Type 'exit' to quit.\n")
    while True:
        q = input("You: ")
        if q.strip().lower() in ("exit", "quit"):
            break
        result = agent.invoke({"question": q})
        print(f"\nAI:\n{result['answer']}\n" + "-" * 60 + "\n")