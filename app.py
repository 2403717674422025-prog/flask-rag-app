from flask import Flask, render_template, request
import os
import re
import numpy as np
import faiss
import requests

from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Global storage
stored_chunks = []
vector_index = None
bm25 = None
chat_history = []

# ---------------------------
# 🔥 SMART CHUNKING
# ---------------------------
def smart_chunk(text, chunk_size=200, overlap=50):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current = []

    for sentence in sentences:
        current.append(sentence)
        if len(" ".join(current).split()) >= chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:]

    if current:
        chunks.append(" ".join(current))

    return chunks


# ---------------------------
# 🔥 QUERY EXPANSION
# ---------------------------
def expand_query(query):
    return [
        query,
        f"Explain {query}",
        f"What is {query}",
        f"Give details about {query}"
    ]


# ---------------------------
# 🔥 HYBRID SEARCH
# ---------------------------
def hybrid_search(query, k=5):
    # FAISS
    query_emb = model.encode([query])
    query_emb = np.array(query_emb).astype('float32')
    _, faiss_idx = vector_index.search(query_emb, k)

    faiss_results = [stored_chunks[i] for i in faiss_idx[0]]

    # BM25
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_idx = np.argsort(bm25_scores)[::-1][:k]
    bm25_results = [stored_chunks[i] for i in bm25_idx]

    return list(set(faiss_results + bm25_results))


# ---------------------------
# 🔥 RERANKING
# ---------------------------
def rerank(query, chunks, top_k=3):
    query_emb = model.encode([query])[0]

    scored = []
    for chunk in chunks:
        chunk_emb = model.encode([chunk])[0]
        score = np.dot(query_emb, chunk_emb)
        scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    return [c[0] for c in scored[:top_k]]


# ---------------------------
# 🔥 CONTEXT COMPRESSION
# ---------------------------
def compress_context(chunks):
    return "\n".join(chunk[:300] for chunk in chunks)


# ---------------------------
# 🔥 CONFIDENCE SCORE
# ---------------------------
def confidence_score(query, chunks):
    query_emb = model.encode([query])[0]

    scores = []
    for chunk in chunks:
        emb = model.encode([chunk])[0]
        scores.append(np.dot(query_emb, emb))

    return round(float(np.mean(scores)), 2)


# ---------------------------
# MAIN ROUTE
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    global stored_chunks, vector_index, bm25, chat_history

    answer = ""

    if request.method == "POST":

        # 📄 PDF Upload
        if "pdf" in request.files:
            file = request.files["pdf"]

            if file.filename != "":
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(filepath)

                reader = PdfReader(filepath)
                text = ""

                for page_num, page in enumerate(reader.pages):
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted

                # Chunking
                raw_chunks = smart_chunk(text)

                # Store with metadata
                stored_chunks = [
                    (chunk, file.filename, i)
                    for i, chunk in enumerate(raw_chunks)
                ]

                texts = [c[0] for c in stored_chunks]

                # Embeddings
                embeddings = model.encode(texts)
                embeddings = np.array(embeddings).astype('float32')

                # FAISS
                dimension = embeddings.shape[1]
                vector_index = faiss.IndexFlatL2(dimension)
                vector_index.add(embeddings)

                # BM25
                tokenized = [t.split() for t in texts]
                bm25 = BM25Okapi(tokenized)

                answer = "✅ PDF processed successfully!"

        # 💬 Query
        elif "query" in request.form:
            query = request.form.get("query")

            if vector_index is None:
                answer = "⚠️ Upload a PDF first"
            else:
                queries = expand_query(query)

                all_results = []

                for q in queries:
                    all_results.extend(hybrid_search(q))

                unique_chunks = list(set(all_results))

                # Extract text only
                chunk_texts = [c[0] for c in unique_chunks]

                top_chunks = rerank(query, chunk_texts)
                context = compress_context(top_chunks)

                # Memory
                history_text = "\n".join([
                    f"Q: {h['q']}\nA: {h['a']}"
                    for h in chat_history[-3:]
                ])

                prompt = f"""
You are a helpful assistant.

Conversation:
{history_text}

Context:
{context}

Question:
{query}

Answer in clear bullet points.
"""

                # 🔥 OLLAMA CALL
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "phi",
                        "prompt": prompt,
                        "stream": False
                    }
                )

                data = response.json()

                if "response" in data:
                    answer = data["response"]

                    # Save memory
                    chat_history.append({"q": query, "a": answer})

                    # Confidence
                    conf = confidence_score(query, top_chunks)
                    answer += f"\n\n🔎 Confidence: {conf}"

                    # Citations
                    citations = "\n".join([
                        f"{c[1]} (chunk {c[2]})"
                        for c in unique_chunks[:3]
                    ])

                    answer += f"\n\n📌 Sources:\n{citations}"

                else:
                    answer = "❌ LLM Error"

    return render_template("index.html", answer=answer)


if __name__ == "__main__":
    app.run(debug=True)