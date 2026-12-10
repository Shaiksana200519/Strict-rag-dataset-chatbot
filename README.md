# ✨ Strict RAG Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **Sentence-Transformers**, **FAISS / NumPy**, and **Groq LLMs** that answers questions strictly from uploaded CSV/JSON datasets with row-level citations and out-of-domain hallucination guardrails.

## 🚀 Key Features
- **Semantic Vector Search:** Encodes dataset rows with `all-MiniLM-L6-v2` and retrieves top-$K$ matches using cosine similarity (`FAISS IndexFlatIP` with NumPy fallback).
- **Strict Grounding & Refusal Guardrail:** Enforces a configurable similarity threshold (`0.30` default) and `temperature=0.0` prompting so out-of-dataset questions return *"I could not find this information in the provided dataset."*
- **Source Row Citations:** Every verified answer cites exact dataset rows (e.g., `[Row-1]`) alongside expandable similarity scores.
- **Automated 10-Question Evaluation Suite:** Built-in test runner covering factual, paraphrased, and out-of-dataset queries with exportable `test_report.csv`.
- **Custom Dataset Support:** Upload any `.csv` or `.json` file directly in the sidebar.

## 🛠️ Tech Stack
- **Frontend:** Streamlit (Custom Dark Theme)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Index:** FAISS (`IndexFlatIP`) / NumPy Cosine Similarity
- **LLM Inference:** Groq API (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`)

## ⚙️ Local Setup & Run

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/strict-rag-dataset-chatbot.git](https://github.com/YOUR_USERNAME/strict-rag-dataset-chatbot.git)
   cd strict-rag-dataset-chatbot