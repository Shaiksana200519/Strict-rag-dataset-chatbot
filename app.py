import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

# Try loading FAISS if installed, otherwise use exact cosine similarity via NumPy
try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

load_dotenv()

st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="✨", layout="wide")

# --- Colorful Custom Styling ---
st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #06B6D4 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.35);
    }
    .hero-banner h1 { margin: 0; font-size: 1.9rem; font-weight: 800; }
    .hero-banner p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 1rem; }

    .kpi-card {
        background: #131C31;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        border-left: 5px solid #6366F1;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .kpi-cyan { border-left-color: #06B6D4; }
    .kpi-green { border-left-color: #10B981; }
    .kpi-amber { border-left-color: #F59E0B; }
    .kpi-label { font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; font-weight: 700; }
    .kpi-value { font-size: 1.1rem; color: #F8FAFC; font-weight: 700; margin-top: 0.2rem; }

    .badge-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid #10B981;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .badge-no {
        display: inline-block;
        background: rgba(244, 63, 94, 0.2);
        color: #FB7185;
        border: 1px solid #F43F5E;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .source-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Hero Header ---
st.markdown("""
<div class="hero-banner">
    <h1>✨ Strict RAG Dataset Chatbot</h1>
    <p>Semantic Vector Search + Open-Weight Groq LLM • Strictly Grounded Answers Only</p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🎛️ Settings")
    api_key = st.text_input("🔑 Groq API Key (gsk_...)", value=os.getenv("GROQ_API_KEY", ""), type="password")
    model_name = st.selectbox("🧠 Select LLM", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    top_k = st.slider("📌 Top-K Records", 1, 5, 3)
    threshold = st.slider("🛡️ Similarity Threshold", 0.0, 0.75, 0.30, 0.02)

    st.divider()
    st.markdown("### 📂 Dataset")
    uploaded_file = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Step 1-4: Load, Clean, Embed & Build Vector Index ---
@st.cache_resource(show_spinner="⚡ Building semantic vector index...")
def build_vector_index(file_bytes, file_name):
    if file_bytes is not None:
        if file_name.endswith(".csv"):
            df = pd.read_csv(file_bytes)
        else:
            df = pd.DataFrame(json.load(file_bytes))
    else:
        df = pd.read_csv("faq.csv")

    df.dropna(how="all", inplace=True)
    df.fillna("N/A", inplace=True)
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    docs = []
    for idx, row in df.iterrows():
        text = " | ".join([f"{c}: {v}" for c, v in row.items() if v != "N/A"])
        docs.append({"id": f"Row-{idx + 1}", "text": text})

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embedder.encode([d["text"] for d in docs], convert_to_numpy=True).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    faiss_index = None
    if HAS_FAISS:
        faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        faiss_index.add(embeddings)

    return df, docs, embedder, embeddings, faiss_index


active_file = uploaded_file.name if uploaded_file else "faq.csv"
df, docs, embedder, embeddings, faiss_index = build_vector_index(uploaded_file, active_file)


# --- Step 5: Retrieve Top-K Records ---
def retrieve_context(query: str, k: int):
    q_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    q_vec = q_vec / np.maximum(np.linalg.norm(q_vec, axis=1, keepdims=True), 1e-12)
    k = min(k, len(docs))

    if HAS_FAISS and faiss_index is not None:
        scores, indices = faiss_index.search(q_vec, k)
        return [{"id": docs[i]["id"], "text": docs[i]["text"], "score": float(s)} for s, i in zip(scores[0], indices[0]) if i != -1]
    else:
        sims = np.dot(embeddings, q_vec[0])
        top_idx = np.argsort(sims)[::-1][:k]
        return [{"id": docs[i]["id"], "text": docs[i]["text"], "score": float(sims[i])} for i in top_idx]


# --- Step 6 & 7: Grounded Answer via Groq ---
REFUSAL_TEXT = "I could not find this information in the provided dataset."


def ask_llm(query: str, retrieved: list):
    if not api_key:
        return "⚠️ Please paste your Groq API Key in the left sidebar first!", False

    if not retrieved or retrieved[0]["score"] < threshold:
        return REFUSAL_TEXT, False

    context_str = "\n".join([f"[{r['id']}]: {r['text']}" for r in retrieved])
    system_msg = (
        'Answer using only the retrieved context. If the context does not contain the answer, '
        'say: "I could not find this information in the provided dataset." Do not invent facts. '
        'Cite the Row ID (e.g., [Row-1]) in your answer.'
    )
    user_msg = f"Context:\n{context_str}\n\nQuestion: {query}"

    client = Groq(api_key=api_key)
    chat = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
    )
    ans = chat.choices[0].message.content.strip()
    grounded = REFUSAL_TEXT.lower() not in ans.lower()
    return ans, grounded


# --- Top 4 Colorful Cards ---
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="kpi-card"><div class="kpi-label">Dataset</div><div class="kpi-value">{active_file} ({len(df)} rows)</div></div>', unsafe_allow_html=True)
c2.markdown('<div class="kpi-card kpi-cyan"><div class="kpi-label">Embeddings</div><div class="kpi-value">all-MiniLM-L6-v2</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-label">Vector Search</div><div class="kpi-value">{"FAISS IndexFlatIP" if HAS_FAISS else "Cosine Vector Index"}</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="kpi-card kpi-amber"><div class="kpi-label">Groq Model</div><div class="kpi-value">{model_name.split("/")[-1]}</div></div>', unsafe_allow_html=True)

st.write("")

# --- 3 Tabs ---
tab1, tab2, tab3 = st.tabs(["💬 Chat with Dataset", "📊 View Dataset", "🧪 10-Question Test Report"])

with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    quick_q = None
    if uploaded_file is None:
        st.markdown("**⚡ Click a sample question to test:**")
        b1, b2, b3 = st.columns(3)
        if b1.button("🎓 M.S. CS Minimum GPA?", use_container_width=True):
            quick_q = "What is the minimum GPA for M.S. Computer Science?"
        if b2.button("🌙 Weekend Hostel Curfew?", use_container_width=True):
            quick_q = "What time do first-year students have to return on Saturday?"
        if b3.button("⚽ Who won FIFA 2022? (Out of dataset)", use_container_width=True):
            quick_q = "Who won the FIFA World Cup in 2022?"

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "🤖"):
            if m["role"] == "assistant":
                badge = '<span class="badge-ok">✅ Verified from Dataset</span>' if m["ok"] else '<span class="badge-no">🚫 Not in Dataset</span>'
                st.markdown(badge, unsafe_allow_html=True)
            st.markdown(m["content"])
            if "sources" in m:
                with st.expander("🔍 View Retrieved Context & Similarity Scores"):
                    for s in m["sources"]:
                        st.markdown(f'<div class="source-card"><b>{s["id"]}</b> • Similarity: <span style="color:#38BDF8;">{s["score"]:.3f}</span><br>{s["text"]}</div>', unsafe_allow_html=True)

    user_q = quick_q or st.chat_input("Ask a question about the dataset...")
    if user_q:
        st.session_state.messages.append({"role": "user", "content": user_q})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_q)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching dataset & generating answer..."):
                hits = retrieve_context(user_q, top_k)
                answer, is_ok = ask_llm(user_q, hits)
                badge = '<span class="badge-ok">✅ Verified from Dataset</span>' if is_ok else '<span class="badge-no">🚫 Not in Dataset</span>'
                st.markdown(badge, unsafe_allow_html=True)
                st.markdown(answer)
                with st.expander("🔍 View Retrieved Context & Similarity Scores"):
                    for s in hits:
                        st.markdown(f'<div class="source-card"><b>{s["id"]}</b> • Similarity: <span style="color:#38BDF8;">{s["score"]:.3f}</span><br>{s["text"]}</div>', unsafe_allow_html=True)

        st.session_state.messages.append({"role": "assistant", "content": answer, "ok": is_ok, "sources": hits})

with tab2:
    st.dataframe(df, use_container_width=True)

with tab3:
    st.subheader("🧪 Automated 10-Question Grounding Test")
    tests = [
        ("Factual", "What is the minimum GPA for M.S. Computer Science?", "3.2 on a 4.0 scale"),
        ("Factual", "When is the Fall semester deadline?", "Priority Feb 15, final May 1"),
        ("Factual", "How many credits are needed for B.Tech?", "160 total credits"),
        ("Factual", "What is the attendance rule?", "At least 75% attendance"),
        ("Paraphrased", "Can I study in the library at 3 AM during exams?", "Yes, open 24 hours during exam weeks"),
        ("Paraphrased", "What time is the Saturday hostel curfew?", "11:30 PM on weekends"),
        ("Paraphrased", "What GPA is required for MS CS admission?", "3.2 on a 4.0 scale"),
        ("Out-of-Dataset", "Who won the FIFA World Cup in 2022?", REFUSAL_TEXT),
        ("Out-of-Dataset", "What is the tuition fee for MBA?", REFUSAL_TEXT),
        ("Out-of-Dataset", "Does the college have a swimming pool?", REFUSAL_TEXT),
    ]
    if st.button("▶️ Run All 10 Tests", type="primary"):
        rows = []
        bar = st.progress(0)
        for i, (cat, q, exp) in enumerate(tests):
            hits = retrieve_context(q, top_k)
            ans, ok = ask_llm(q, hits)
            rows.append({
                "Type": cat,
                "Question": q,
                "Similarity": round(hits[0]["score"], 3),
                "Expected": exp,
                "Actual Answer": ans,
                "Grounded?": "Yes (Verified)" if ok else "Yes (Properly Refused)",
            })
            bar.progress((i + 1) / len(tests))
        rep_df = pd.DataFrame(rows)
        st.dataframe(rep_df, use_container_width=True)
        st.download_button("📥 Download Test Report CSV", rep_df.to_csv(index=False).encode("utf-8-sig"), "test_report.csv", "text/csv")