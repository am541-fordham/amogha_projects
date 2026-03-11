import os
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
from time import perf_counter
from openai import OpenAI

# -----------------------------
# Page config (pretty UI)
# -----------------------------
st.set_page_config(
    page_title="Fordham RAG Assistant",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; }
      .big-title { font-size: 2.1rem; font-weight: 800; margin-bottom: 0.25rem; }
      .subtle { color: rgba(0,0,0,0.55); margin-top: 0; }
      .pill {
        display: inline-block; padding: 0.25rem 0.6rem; border-radius: 999px;
        background: rgba(0,0,0,0.06); margin-right: 0.35rem; font-size: 0.85rem;
      }
      .source-card {
        border: 1px solid rgba(0,0,0,0.10);
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
        background: rgba(0,0,0,0.02);
        margin-bottom: 0.7rem;
      }
      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; }
      .small { font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Helpers: load data once
# -----------------------------
@st.cache_data(show_spinner=True)
def load_store(emb_path: str, chunks_path: str):
    emb = np.load(emb_path).astype(np.float32)
    # normalize for cosine similarity
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    return emb, chunks


def get_client():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        st.error("OPENAI_API_KEY is not set. Set it in your terminal before running Streamlit.")
        st.stop()
    return OpenAI(api_key=key)


def embed_text(client: OpenAI, text: str, model: str):
    resp = client.embeddings.create(model=model, input=[text])
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    vec /= (np.linalg.norm(vec) + 1e-12)
    return vec


def retrieve(embeddings: np.ndarray, chunks: list, query_vec: np.ndarray, k: int):
    scores = embeddings @ query_vec
    top_idx = np.argsort(-scores)[:k]
    results = []
    for idx in top_idx:
        c = chunks[idx]
        results.append(
            {
                "rank": len(results) + 1,
                "score": float(scores[idx]),
                "source_file": c.get("source_file") or c.get("filename") or "unknown",
                "chunk_id": c.get("chunk_id", idx),
                "text": c.get("text") or c.get("content") or "",
            }
        )
    return results


def build_prompt(question: str, retrieved_chunks: list, max_context_chars: int = 12000):
    parts = []
    total = 0
    for r in retrieved_chunks:
        header = f"[Source: {r['source_file']} | Chunk: {r['chunk_id']} | Score: {r['score']:.3f}]"
        block = header + "\n" + (r["text"] or "").strip()
        if total + len(block) > max_context_chars:
            break
        parts.append(block)
        total += len(block)

    context = "\n\n---\n\n".join(parts)

    system = (
        "You are a helpful assistant answering questions about Fordham University using the provided context. "
        "Use ONLY the context. If the answer is not in the context, say: "
        "\"I couldn't find that in the provided documents.\" "
        "Be concise, factual, and avoid guessing."
    )

    user = f"""
CONTEXT:
{context}

QUESTION:
{question}

INSTRUCTIONS:
- Answer using ONLY the context.
- If context does not contain the answer, say: "I couldn't find that in the provided documents."
- If useful, use short bullet points.
- End with citations in this format: (Source: <file>, chunk <id>)
"""
    return system, user


def generate_answer(client: OpenAI, question: str, retrieved_chunks: list, model: str):
    system, user = build_prompt(question, retrieved_chunks)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content


# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.markdown("## ⚙️ Settings")

embedding_model = st.sidebar.selectbox(
    "Embedding model",
    ["text-embedding-3-small", "text-embedding-3-large"],
    index=0,
)

gen_model = st.sidebar.selectbox(
    "Answer model",
    ["gpt-4o-mini", "gpt-4o"],
    index=0,
)

k = st.sidebar.slider("Top-k chunks to retrieve", min_value=3, max_value=12, value=6, step=1)
show_chunks = st.sidebar.toggle("Show retrieved chunks", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div class='subtle small'>Tip: If answers feel incomplete, increase k. If they feel noisy, reduce k.</div>",
    unsafe_allow_html=True,
)

mode = st.sidebar.radio("Mode", ["Ask", "Evaluate"], index=0)

# -----------------------------
# Load data store + client (IMPORTANT: defined once, used everywhere)
# -----------------------------
# ✅ Change these to match your actual filenames
EMB_PATH = "fordham_embeddings.npy"      # or "fordham_embeddings.npy" / "fordham_embeddings.npy" etc.
CHUNKS_PATH = "chunked_docs.json"        # or "chunked_docs.json"

embeddings, chunks = load_store(EMB_PATH, CHUNKS_PATH)

# Bulletproof: keep client in session_state so it never "disappears" on reruns
if "client" not in st.session_state:
    st.session_state.client = get_client()
client = st.session_state.client

# -----------------------------
# Main UI header
# -----------------------------
st.markdown("<div class='big-title'>🎓 Fordham RAG Assistant</div>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtle'>Ask a question about Fordham. I’ll retrieve relevant pages from your dataset and answer using only that context.</p>",
    unsafe_allow_html=True,
)

# -----------------------------
# ASK MODE
# -----------------------------
if mode == "Ask":
    colA, colB = st.columns([1.4, 1])

    with colA:
        question = st.text_input(
            "Your question",
            placeholder="e.g., How do I apply for financial aid? What programs does Gabelli offer?",
        )
        ask = st.button("Ask", type="primary", use_container_width=True)

    with colB:
        st.markdown("#### Quick examples")
        ex1 = st.button("How do I apply for financial aid?", use_container_width=True)
        ex2 = st.button("What programs does the Gabelli School of Business offer?", use_container_width=True)
        ex3 = st.button("Where is Fordham located?", use_container_width=True)

    if ex1:
        question = "How do I apply for financial aid?"
        ask = True
    if ex2:
        question = "What programs does the Gabelli School of Business offer?"
        ask = True
    if ex3:
        question = "Where is Fordham located?"
        ask = True

    if ask and question.strip():
        t0 = perf_counter()
        with st.spinner("Retrieving relevant chunks..."):
            q_vec = embed_text(client, question.strip(), embedding_model)
            retrieved = retrieve(embeddings, chunks, q_vec, k=k)

        with st.spinner("Generating answer..."):
            answer = generate_answer(client, question.strip(), retrieved, gen_model)

        st.markdown("### ✅ Answer")
        st.write(answer)

        st.markdown("### 📌 Sources")
        for r in retrieved[: min(5, len(retrieved))]:
            st.markdown(
                f"""
                <div class="source-card">
                  <div>
                    <span class="pill">score: {r['score']:.3f}</span>
                    <span class="pill mono">{r['source_file']}</span>
                    <span class="pill">chunk {r['chunk_id']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if show_chunks:
            st.markdown("### 🔎 Retrieved chunks")
            for r in retrieved:
                with st.expander(f"#{r['rank']} • {r['source_file']} • chunk {r['chunk_id']} • score {r['score']:.3f}"):
                    st.write(r["text"])

        st.caption(f"Done in {perf_counter() - t0:.2f}s")

    elif "ask" in locals() and ask:
        st.warning("Type a question first.")

# -----------------------------
# EVALUATE MODE
# -----------------------------
else:
    st.markdown("## 🧪 Evaluation")
    st.write("Runs a quick retrieval sanity check on a small question set and reports Hit@k and MRR@k.")

    eval_set = [
        {
            "q": "Where is Fordham University located?",
            "keywords": ["new york", "bronx", "lincoln center"],
            "source_hints": ["about", "visit", "directions"],
        },
        {
            "q": "How do I apply for financial aid?",
            "keywords": ["fafsa", "financial aid", "scholarship"],
            "source_hints": ["financial-aid", "student-financial-services", "admissions"],
        },
        {
            "q": "What programs does the Gabelli School of Business offer?",
            "keywords": ["gabelli", "programs", "mba", "ms"],
            "source_hints": ["gabelli", "business"],
        },
    ]

    run_eval = st.button("Run evaluation", type="primary")

    def _norm(s):
        return re.sub(r"\s+", " ", (s or "").lower()).strip()

    def _contains_any(text, keywords):
        t = _norm(text)
        return any(_norm(k) in t for k in keywords)

    if run_eval:
        rows = []
        hits = 0
        rr_sum = 0.0
        k_eval = k  # reuse sidebar k
        t0 = perf_counter()

        with st.spinner("Running evaluation..."):
            for item in eval_set:
                q = item["q"]
                keywords = item.get("keywords", [])
                hints = [h.lower() for h in item.get("source_hints", [])]

                q_vec = embed_text(client, q, embedding_model)
                retrieved = retrieve(embeddings, chunks, q_vec, k_eval)

                first_hit = None
                for i, r in enumerate(retrieved, start=1):
                    blob = (r.get("text", "") + " " + r.get("source_file", ""))
                    ok_kw = bool(keywords) and _contains_any(blob, keywords)
                    ok_hint = bool(hints) and any(h in (r.get("source_file") or "").lower() for h in hints)
                    if ok_kw or ok_hint:
                        first_hit = i
                        break

                hit = 1 if first_hit else 0
                rr = (1.0 / first_hit) if first_hit else 0.0
                hits += hit
                rr_sum += rr

                rows.append(
                    {
                        "question": q,
                        f"hit@{k_eval}": hit,
                        "first_hit_rank": first_hit,
                        "top1_source": retrieved[0]["source_file"] if retrieved else None,
                        "top1_score": retrieved[0]["score"] if retrieved else None,
                    }
                )

        df = pd.DataFrame(rows)
        st.markdown("### Retrieval results")
        st.dataframe(df, use_container_width=True)

        st.markdown("### Summary")
        st.write(
            {
                f"Hit@{k_eval}": round(hits / len(eval_set), 3),
                f"MRR@{k_eval}": round(rr_sum / len(eval_set), 3),
                "Eval questions": len(eval_set),
                "Time (s)": round(perf_counter() - t0, 2),
            }
        )

        st.info("Want stronger evaluation? Add more questions + expected sources/keywords to eval_set.")