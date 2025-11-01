import os
from pathlib import Path
from tqdm import tqdm
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# --- CONFIG ---
DATA_PATH = Path("data")
INDEX_PATH = Path("index/faiss_index")

def load_documents(data_path: Path):
    """Loads all text and PDF documents from /data folder."""
    docs = []
    for file_path in tqdm(list(data_path.glob("**/*")), desc="📄 Loading documents"):
        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path))
        elif file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif file_path.suffix.lower() == ".md":
            loader = TextLoader(str(file_path))
        else:
            continue  # skip unsupported file types

        try:
            docs.extend(loader.load())
        except Exception as e:
            print(f"⚠️ Skipping {file_path.name}: {e}")
    return docs

def main():
    print("[1/3] Loading documents...")
    documents = load_documents(DATA_PATH)
    print(f"✅ Loaded {len(documents)} documents.")

    print("[2/3] Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks.")

    print("[3/3] Building embeddings and FAISS index...")
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embedder)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    db.save_local(str(INDEX_PATH))
    print(f"✅ Saved FAISS index to {INDEX_PATH}")

if __name__ == "__main__":
    main()
