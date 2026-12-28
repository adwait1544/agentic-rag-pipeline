import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"


def ingest_pdfs():
    # Clean up any partial database from earlier runs
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    # 1. Load all PDFs placed in the data/ folder
    print(f"Loading PDFs from '{DATA_DIR}/'...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    documents = loader.load()

    if not documents:
        print(f"No PDFs found in '{DATA_DIR}/'. Drop at least one PDF there and try again.")
        return

    print(f"Loaded {len(documents)} page(s) from PDFs.")

    # 2. Split pages into smaller overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # 3. Generate embeddings locally (no API rate limits!) and save to ChromaDB
    print("Generating local embeddings (first run downloads ~90MB model)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Done! Vector database saved to '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    ingest_pdfs()