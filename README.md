# 📄 PDF AI Assistant (RAG System)

This project is a **Retrieval-Augmented Generation (RAG) system** that allows users to upload PDF documents and ask questions based on their content.

It combines **semantic search (FAISS)** with a **local LLM (Ollama)** to generate accurate, context-aware answers.

---

## 🚀 Features

- 📄 Upload and process PDFs
- 🧠 Intelligent chunking for better retrieval
- 🔍 Semantic search using FAISS
- 🤖 Local LLM integration (Mistral / Phi via Ollama)
- 💬 Conversational Q&A
- 📊 Clean UI with structured answers
- 🔗 Context-based answer generation
- 📌 (Advanced) Hybrid retrieval + reranking + query expansion

---

## 🛠️ Tech Stack

- Python
- Flask
- Sentence Transformers
- FAISS
- Ollama (Local LLM)
- HTML + CSS

---

## ⚙️ How it Works

1. Upload a PDF
2. Text is extracted and split into chunks
3. Chunks are converted into embeddings
4. Stored in FAISS vector database
5. User query → embedding → similarity search
6. Relevant chunks retrieved
7. Passed to LLM (Ollama)
8. Answer generated using context

---

## ▶️ Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run Flask app
python app.py