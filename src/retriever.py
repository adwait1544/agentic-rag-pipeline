from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

CHROMA_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetriever:
    def __init__(
        self,
        persist_directory: str = CHROMA_DIR,
        k: int = 10,
        reranker_model: str = RERANKER_MODEL,
    ):
        self.k = k
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        # 1. Load the saved Vector Store (Semantic Search)
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
        )
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})

        # 2. Pull stored chunks from Chroma to build BM25 (Keyword Search)
        stored = self.vectorstore.get()
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]

        if not docs:
            raise ValueError("ChromaDB is empty. Run 'python src/ingestion.py' first!")

        self.bm25_retriever = BM25Retriever.from_documents(docs)
        self.bm25_retriever.k = k

        # 3. Load local Cross-Encoder reranker (first run downloads the model once)
        print(f"Loading Cross-Encoder reranker: {reranker_model}...")
        self.reranker = CrossEncoder(reranker_model)

    def _reciprocal_rank_fusion(
        self,
        result_lists: list[list[Document]],
        weights: list[float],
        c: int = 60,
    ) -> list[Document]:
        """Merges ranked document lists using Reciprocal Rank Fusion (RRF)."""
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for docs, weight in zip(result_lists, weights):
            for rank, doc in enumerate(docs, start=1):
                key = doc.page_content
                doc_map[key] = doc
                scores[key] = scores.get(key, 0.0) + weight / (rank + c)

        sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [doc_map[key] for key in sorted_keys]

    def _rerank(
        self,
        query: str,
        docs: list[Document],
        top_k: int,
    ) -> list[Document]:
        """Scores (query, chunk) pairs jointly and keeps the highest-scoring chunks."""
        if not docs:
            return []

        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(docs, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [doc for doc, _ in ranked[:top_k]]

    def search(
        self,
        query: str,
        top_k: int = 4,
        candidate_k: int = 10,
        use_reranker: bool = True,
    ) -> list[Document]:
        """Runs Vector + BM25 search, fuses via RRF, and optionally reranks with a Cross-Encoder."""
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # Fuse up to 10+10 candidates: 60% semantic meaning + 40% exact keyword match
        fused_docs = self._reciprocal_rank_fusion(
            result_lists=[vector_docs, bm25_docs],
            weights=[0.6, 0.4],
        )

        if not use_reranker:
            return fused_docs[:top_k]

        candidates = fused_docs[:candidate_k]
        return self._rerank(query, candidates, top_k=top_k)


if __name__ == "__main__":
    retriever = HybridRetriever()
    query = input("Ask a question about your PDF: ")

    hybrid_only = retriever.search(query, top_k=3, use_reranker=False)
    reranked = retriever.search(query, top_k=3, use_reranker=True, candidate_k=10)

    print("\n--- BEFORE RERANKER (Hybrid RRF only) ---")
    for i, doc in enumerate(hybrid_only, start=1):
        page = doc.metadata.get("page", "?")
        print(f"[{i}] Page {page}: {doc.page_content[:160].replace(chr(10), ' ')}...")

    print("\n--- AFTER RERANKER (Hybrid RRF + Cross-Encoder) ---")
    for i, doc in enumerate(reranked, start=1):
        page = doc.metadata.get("page", "?")
        print(f"[{i}] Page {page}: {doc.page_content[:160].replace(chr(10), ' ')}...")