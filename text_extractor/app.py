# What this does:
# - Let users upload documents (PDF, DOCX, TXT)
# - Extract text from the files
# - Chunk the text into ~N-token pieces (uses tiktoken if available)
# - Use TF-IDF retrieval to find the most relevant chunks for a question
# - Send the selected chunks + question to a local Ollama model (llava or llama2)
# - Display the model's concise answer and which chunks were used
#
# Run with: streamlit run app.py
# Make sure: ollama serve is running and an appropriate model is installed (ollama list).

import os
import io
import subprocess
import streamlit as st
from typing import List, Tuple

# PDF reading
from PyPDF2 import PdfReader
# DOCX reading
import docx  # python-docx

# Optional tokenizer for accurate token-based chunking
try:
    import tiktoken
    HAS_TIKTOKEN = True
except Exception:
    HAS_TIKTOKEN = False

# Ollama client (optional) — if not installed we use CLI fallback
try:
    import ollama
    from ollama._types import ResponseError
    HAS_OLLAMA_PY = True
except Exception:
    HAS_OLLAMA_PY = False
    ResponseError = Exception

# Simple retrieval tools
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# Configuration / Defaults
# -----------------------
MODEL_VISION = "llava"      # Preferred model (vision+language). Change if you use a different name.
MODEL_TEXT = "llama2"       # Fallback text-only model
DEFAULT_TOKENS_PER_CHUNK = 200
DEFAULT_TOP_K = 5
MAX_CHARS_FROM_CHUNKS = 20000  # Safety cap for prompt size sent to model

# -----------------------
# TEXT EXTRACTION HELPERS
# -----------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF file (bytes) using PyPDF2.
    Returns the concatenated text of all pages.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    parts = []
    for page in reader.pages:
        try:
            # extract_text can return None for some pages; guard with or ""
            parts.append(page.extract_text() or "")
        except Exception:
            # If a page fails, skip it but continue
            continue
    return "\n".join(parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Extract text from a DOCX file (bytes) using python-docx.
    Returns all paragraph texts joined by newline.
    """
    f = io.BytesIO(file_bytes)
    doc = docx.Document(f)
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n".join(paragraphs)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """
    Decode a plain text file (attempt UTF-8 then Latin-1).
    """
    try:
        return file_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return file_bytes.decode("latin-1", errors="ignore")


# -----------------------
# CHUNKING HELPERS
# -----------------------
def _get_tiktoken_encoding():
    """
    Choose a tiktoken encoding if available. Prefer cl100k_base, fallback to gpt2.
    Return None if tiktoken is not usable.
    """
    if not HAS_TIKTOKEN:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        try:
            return tiktoken.get_encoding("gpt2")
        except Exception:
            return None


def chunk_text_tokenwise(text: str, tokens_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK) -> List[str]:
    """
    Use tiktoken to split text into chunks each containing ~tokens_per_chunk tokens.
    If tiktoken is not available or encoding fails, fall back to word-based chunking.
    """
    if not HAS_TIKTOKEN:
        return chunk_text_wordwise(text, tokens_per_chunk)

    enc = _get_tiktoken_encoding()
    if enc is None:
        return chunk_text_wordwise(text, tokens_per_chunk)

    token_ids = enc.encode(text)
    chunks = []
    for i in range(0, len(token_ids), tokens_per_chunk):
        part_ids = token_ids[i : i + tokens_per_chunk]
        chunks.append(enc.decode(part_ids))
    return chunks


def chunk_text_wordwise(text: str, words_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK) -> List[str]:
    """
    Approximate chunking by splitting text on words. This is a fallback when tiktoken isn't installed.
    """
    words = text.split()
    return [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def chunk_text(text: str, tokens_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK) -> List[str]:
    """
    Top-level chunking function: normalizes whitespace and delegates to tokenwise or wordwise chunker.
    """
    # Normalize whitespace so chunking behaves predictably
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    return chunk_text_tokenwise(cleaned, tokens_per_chunk)


# -----------------------
# SIMPLE TF-IDF RETRIEVAL
# -----------------------
def retrieve_top_k(chunks: List[str], query: str, k: int = DEFAULT_TOP_K) -> List[Tuple[int, str, float]]:
    """
    Given a list of chunks and a user query, return top-k tuples:
      (chunk_index, chunk_text, similarity_score)
    Uses TF-IDF vectorizer + cosine similarity.
    """
    if not chunks:
        return []

    # Fit TF-IDF on the chunks + query to get consistent vocab
    vectorizer = TfidfVectorizer().fit(chunks + [query])
    chunk_vecs = vectorizer.transform(chunks)
    query_vec = vectorizer.transform([query])

    # Compute cosine similarity between query and each chunk
    sims = cosine_similarity(query_vec, chunk_vecs).flatten()
    ranked_idx = sims.argsort()[::-1][:k]

    results = [(int(i), chunks[i], float(sims[i])) for i in ranked_idx]
    return results


# -----------------------
# CALL OLLAMA (PYTHON CLIENT OR CLI)
# -----------------------
def build_prompt_from_chunks(chunks_with_meta: List[Tuple[int, str, float]]) -> str:
    """
    Build a single string that includes selected chunks annotated with their indices and scores.
    We limit total characters later when sending to the model.
    """
    parts = []
    for idx, text, score in chunks_with_meta:
        parts.append(f"[CHUNK {idx} | score={score:.3f}]\n{text}\n")
    return "\n".join(parts)


def call_ollama_model(model_name: str, chunks_with_meta: List[Tuple[int, str, float]], question: str) -> str:
    """
    Send a system + user prompt to Ollama. Prefer the Python client if installed,
    otherwise call ollama CLI as a fallback.

    The system prompt forces the model to answer only from the provided chunks.
    """
    context = build_prompt_from_chunks(chunks_with_meta)

    # Safety cap: cut very long contexts to avoid exceeding model prompt limits
    if len(context) > MAX_CHARS_FROM_CHUNKS:
        context = context[:MAX_CHARS_FROM_CHUNKS] + "\n\n...[TRUNCATED]...\n"

    system_prompt = (
        "You are an assistant that answers questions ONLY from the provided document chunks. "
        "If the answer cannot be found in the provided chunks, respond: "
        "'I don't know based on the provided documents.' Be concise and mention which chunk indices you used."
    )

    user_prompt = (
        f"DOCUMENT CHUNKS:\n{context}\n\nQUESTION:\n{question}\n\n"
        "Answer concisely and include the chunk numbers you used."
    )

    # Try Python client first
    if HAS_OLLAMA_PY:
        try:
            resp = ollama.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
            )
            # Most ollama responses have the assistant text at resp["message"]["content"]
            try:
                return resp["message"]["content"]
            except Exception:
                # Fall back to string representation if structure differs
                return str(resp)
        except ResponseError as e:
            # If the Ollama client returned a model->error, bubble up a helpful message
            raise RuntimeError(f"Ollama response error: {e}")
        except Exception as e:
            # If Python client fails for some reason, we will try CLI below
            st.warning(f"Ollama Python client error: {e}. Falling back to CLI.")

    # CLI fallback: run `ollama run <model>` and capture stdout
    cmd = ["ollama", "run", model_name, "--prompt", user_prompt, "--no-stream"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if proc.returncode != 0:
        # Return or raise a tidy error so the UI can show it
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())

    return proc.stdout.strip()


# -----------------------
# STREAMLIT UI
# -----------------------
st.set_page_config(page_title="Document Q&A", layout="wide")
st.title("📄 Document Q&A — Upload files, ask questions")

# Sidebar: instructions & settings
with st.sidebar:
    st.header("How to use")
    st.write(
        "1. Upload one or more documents (PDF, DOCX, TXT).\n"
        "2. Wait for extraction & chunking (approx 200 tokens per chunk by default).\n"
        "3. Ask a question about the uploaded documents and press **Run Q&A**.\n"
        "4. The app retrieves relevant chunks and asks your local Ollama model to answer."
    )
    st.markdown("---")
    st.subheader("Settings")
    chosen_model = st.selectbox("Model to use", options=[MODEL_VISION, MODEL_TEXT], index=0)
    tokens_per_chunk = st.slider("Approx tokens per chunk", 100, 500, DEFAULT_TOKENS_PER_CHUNK, step=50)
    top_k = st.slider("Number of retrieved chunks to include", 1, 10, DEFAULT_TOP_K)
    st.markdown("---")
    if HAS_TIKTOKEN:
        st.success("tiktoken available — accurate token chunking enabled")
    else:
        st.info("tiktoken not installed — using approximate word-based chunking")

# Main upload widget
uploaded_files = st.file_uploader(
    "Upload PDF / DOCX / TXT files (you can select multiple)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

# If user uploaded files, process them
if uploaded_files:
    # 1) Extract text from each uploaded file
    extracted_texts = []
    for uploaded in uploaded_files:
        filename = uploaded.name.lower()
        raw_bytes = uploaded.read()
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(raw_bytes)
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(raw_bytes)
        else:
            text = extract_text_from_txt(raw_bytes)

        st.write(f"✅ Extracted {len(text)} characters from **{uploaded.name}**")
        extracted_texts.append(text)

    # 2) Combine into a single corpus (you could keep metadata per-file if desired)
    combined_text = "\n\n".join(extracted_texts)

    # 3) Chunk the combined text
    with st.spinner("Splitting text into chunks..."):
        chunks = chunk_text(combined_text, tokens_per_chunk)

    st.success(f"Created {len(chunks)} chunks (approx {tokens_per_chunk} tokens each).")

    # Optionally let the user inspect a few chunks
    if st.checkbox("Show first 3 chunks"):
        for i, c in enumerate(chunks[:3]):
            st.markdown(f"**Chunk {i}** (chars: {len(c)}):")
            st.write(c[:1000] + ("..." if len(c) > 1000 else ""))

    # Ask a question about the uploaded docs
    question = st.text_input("Ask a question about the uploaded document(s):")

    if st.button("Run Q&A"):
        if not question.strip():
            st.error("Please type a question before running Q&A.")
        else:
            # 4) Retrieve top-k relevant chunks
            with st.spinner("Retrieving most relevant chunks..."):
                top_chunks = retrieve_top_k(chunks, question, k=top_k)

            st.write("Top relevant chunks (index and similarity):")
            for idx, txt, score in top_chunks:
                st.write(f"- Chunk {idx} (score = {score:.3f}) — {len(txt)} chars")

            # 5) Build prompt + call model
            with st.spinner("Asking the local model to answer..."):
                try:
                    answer_text = call_ollama_model(chosen_model, top_chunks, question)
                    st.subheader("Answer")
                    st.write(answer_text)

                    # Also show the chunk indices used for easy reference
                    used_indices = [idx for idx, _, _ in top_chunks]
                    st.caption(f"Chunks provided to the model: {used_indices}")
                except Exception as e:
                    st.error(f"Model call failed: {e}")
                    st.info("Make sure `ollama serve` is running and the chosen model is installed (check `ollama list`).")
else:
    st.info("Upload documents to get started.")
