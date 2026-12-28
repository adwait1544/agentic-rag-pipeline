import os
import time
import pandas as pd
import streamlit as st
from src.agent import build_agent

st.set_page_config(
    page_title="Agentic RAG & SQL Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("Agentic RAG & SQL Research Assistant")
st.caption(
    "LangGraph agent routing between Hybrid PDF Search (ChromaDB + BM25) and SQLite"
)


@st.cache_resource
def load_agent():
    return build_agent()


agent = load_agent()

# Keep chat history across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: architecture summary + RAGAS benchmark table
with st.sidebar:
    st.header("How It Works")
    st.markdown(
        "- **Router:** Automatically selects `SQL` or `RAG`.\n"
        "- **RAG:** Hybrid search (60% Vector + 40% BM25 via RRF) + Cross-Encoder reranker + relevance grader.\n"
        "- **SQL:** Generates read-only `SELECT` queries against `quarterly_metrics`."
    )

    if os.path.exists("eval_summary.csv"):
        st.divider()
        st.subheader("RAGAS Benchmark")
        summary_df = pd.read_csv("eval_summary.csv")
        st.dataframe(summary_df, hide_index=True, use_container_width=True)

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            with st.expander("View Agent Trace & Retrieved Context"):
                for line in msg["details"]["steps"]:
                    st.write(line)
                st.text(msg["details"]["context"])

# Handle new user input
if prompt := st.chat_input("Ask about your PDFs or the quarterly_metrics SQL table..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps = []
        final_context = ""
        final_answer = ""
        route_used = ""
        start = time.perf_counter()

        with st.status("Running LangGraph workflow...", expanded=True) as status:
            for event in agent.stream({"question": prompt}):
                for node_name, output in event.items():
                    if node_name == "router":
                        route_used = output["route"].upper()
                        step_msg = f"**Router:** Selected `{route_used}` tool"
                    elif node_name == "rag":
                        final_context = output["context"]
                        step_msg = "**RAG:** Retrieved & reranked chunks (Vector + BM25 → Cross-Encoder)"
                    elif node_name == "grade":
                        step_msg = f"**Grader:** Context relevant? `{output['is_relevant']}`"
                    elif node_name == "rewrite":
                        step_msg = f"**Self-Correction:** Rewrote query to `{output['search_query']}`"
                    elif node_name == "sql":
                        final_context = output["context"]
                        step_msg = "**SQL:** Executed read-only SQLite query"
                    elif node_name == "generate":
                        final_answer = output["answer"]
                        step_msg = "**Generate:** Produced grounded answer"
                    else:
                        step_msg = f"**{node_name}** completed"

                    steps.append(step_msg)
                    st.write(step_msg)

            latency_ms = int((time.perf_counter() - start) * 1000)
            status.update(
                label=f"Completed via {route_used or 'Agent'} in {latency_ms} ms",
                state="complete",
                expanded=False,
            )

        st.markdown(final_answer)

        with st.expander("View Agent Trace & Retrieved Context"):
            for line in steps:
                st.write(line)
            st.text(final_context)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
            "details": {"steps": steps, "context": final_context},
        }
    )