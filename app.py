import os
from pathlib import Path
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai

# --- CONFIG ---
INDEX_PATH = Path("index/faiss_index")

# Configure Gemini
USE_GEMINI = bool(os.getenv("GEMINI_API_KEY"))
if USE_GEMINI:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="RAG • Quantum Computing", page_icon="🧪")
st.title("RAG • Quantum Computing")
st.caption("Retrieval-Augmented app using FAISS + sentence-transformers; powered by Gemini or local summarizer.")

@st.cache_resource(show_spinner=False)
def load_index():
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if not INDEX_PATH.exists():
        st.error("❌ FAISS index not found. Please run `python ingest.py` first.")
        st.stop()
    db = FAISS.load_local(str(INDEX_PATH), embedder, allow_dangerous_deserialization=True)
    return db

with st.sidebar:
    st.header("Settings")
    k = st.slider("Top-k retrieved chunks", 1, 10, 5, 1)
    st.markdown("---")
    st.write(f"Index path: `{INDEX_PATH}`")
    if USE_GEMINI:
        st.success("✅ Gemini API detected and configured.")
    else:
        st.warning("⚠️ Gemini not configured — using local summarizer only.")

# --- LOAD INDEX ---
db = load_index()
retriever = db.as_retriever(search_type="similarity", k=k)

# --- USER INPUT ---
query = st.text_input("Ask a quantum-computing question:", placeholder="e.g., Explain quantum entanglement.")
ask = st.button("Ask")

# --- HELPER: Local Summary ---
def local_summarize(chunks):
    text = "\n\n".join([c.page_content.strip() for c in chunks])
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    summary = ". ".join(sentences[:6]) + ("." if sentences else "")
    return summary

# --- MAIN EXECUTION ---
if ask and query.strip():
    with st.spinner("🔎 Searching knowledge base..."):
        docs = retriever.invoke(query)

    # --- SHOW RETRIEVED DOCS ---
    with st.expander("📚 Retrieved sources"):
        for i, d in enumerate(docs, 1):
            meta = d.metadata or {}
            src = meta.get("source", "N/A")
            st.markdown(f"**{i}.** `{src}`")
            st.write(d.page_content[:400] + ("..." if len(d.page_content) > 400 else ""))

    # --- BUILD PROMPT ---
    context = "\n\n".join([d.page_content for d in docs])
    prompt = f"""
You are a helpful and knowledgeable assistant specializing in quantum computing.
Answer the QUESTION based on the CONTEXT provided.
Keep the answer concise, accurate, and easy to read.

CONTEXT:
{context}

QUESTION:
{query}
"""

    # --- GEMINI INTEGRATION ---
    if USE_GEMINI:
        try:
            with st.spinner("🤖 Generating answer with Gemini..."):
                model_names = [
                    "gemini-2.5-flash",        # fast default
                    "gemini-2.5-pro",          # more powerful
                    "gemini-flash-latest",     # fallback
                    "gemini-pro-latest"        # fallback
                ]
                response = None
                for model_name in model_names:
                    try:
                        model = genai.GenerativeModel(model_name)
                        response = model.generate_content(prompt)
                        st.caption(f"✨ Used model: {model_name}")
                        break
                    except Exception as e:
                        st.write(f"⚠️ {model_name} not supported ({e})")
                        continue

                if response:
                    st.subheader("Answer (Gemini)")
                    st.write(response.text)
                else:
                    st.error("⚠️ All Gemini models failed. Showing fallback summary.")
                    st.subheader("Answer (local fallback)")
                    st.write(local_summarize(docs))
        except Exception as e:
            st.error(f"⚠️ Gemini API error: {e}")
            st.subheader("Answer (local fallback)")
            st.write(local_summarize(docs))
    else:
        st.subheader("Answer (local, no external model)")
        st.write(local_summarize(docs))
        st.caption("Tip: Set GEMINI_API_KEY to enable Gemini-based generation.")
