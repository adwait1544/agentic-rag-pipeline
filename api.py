import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.agent import build_agent

app = FastAPI(
    title="Agentic RAG & SQL API",
    description="REST API for the LangGraph Hybrid RAG + Text-to-SQL assistant.",
    version="1.0.0",
)

agent = build_agent()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    route: str
    answer: str
    context: str
    retries: int
    latency_ms: int


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.perf_counter()
    result = agent.invoke({"question": payload.question})
    latency_ms = int((time.perf_counter() - start) * 1000)

    return QueryResponse(
        question=payload.question,
        route=result.get("route", "unknown"),
        answer=result.get("answer", ""),
        context=result.get("context", ""),
        retries=result.get("retries", 0),
        latency_ms=latency_ms,
    )