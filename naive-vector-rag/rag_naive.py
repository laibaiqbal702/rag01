"""
Approach 1: Naive (Standard) Vector RAG
Pipeline: load -> chunk -> embed -> FAISS index -> top-k retrieval -> LLM answer
"""
import os
import argparse
import glob
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------- 1. Document loading ----------
def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        if path.endswith(".txt"):
            text = open(path, encoding="utf-8").read()
        elif path.endswith(".pdf"):
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        else:
            continue
        docs.append({"source": os.path.basename(path), "text": text})
    print(f"[load] {len(docs)} documents loaded from '{folder}'")
    return docs


# ---------- 2. Chunking ----------
def chunk_documents(docs, size=120, overlap=30):
    chunks = []
    for d in docs:
        words = d["text"].split()
        step = size - overlap
        for i in range(0, max(len(words), 1), step):
            piece = " ".join(words[i:i + size])
            if piece:
                chunks.append({"source": d["source"], "text": piece})
            if i + size >= len(words):
                break
    print(f"[chunk] {len(chunks)} chunks (size={size} words, overlap={overlap})")
    return chunks


# ---------- 3. Embedding + indexing ----------
def build_index(chunks, model):
    emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product == cosine (vectors normalised)
    index.add(emb)
    print(f"[index] FAISS index built: {index.ntotal} vectors, dim={emb.shape[1]}")
    return index


# ---------- 4. Retrieval ----------
def retrieve(query, model, index, chunks, k=3):
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, k)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0])]


# ---------- 5. Generation ----------
def generate(query, hits):
    context = "\n\n".join(f"[{i+1}] ({c['source']}) {c['text']}" for i, (c, _) in enumerate(hits))
    prompt = (
        "Answer the question using ONLY the context below. "
        "Cite sources like [1]. If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    # Fallback so the project runs without an API key
    return ("(No ANTHROPIC_API_KEY set - showing best retrieved passage instead of an LLM answer)\n"
            + hits[0][0]["text"])


def answer(query, model, index, chunks, k):
    hits = retrieve(query, model, index, chunks, k)
    print("\n--- Retrieved chunks ---")
    for rank, (c, s) in enumerate(hits, 1):
        print(f"#{rank} score={s:.3f} source={c['source']}\n   {c['text'][:150]}...")
    print("\n--- Generated answer ---")
    print(generate(query, hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--query", help="Ask one question and exit")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    model = SentenceTransformer(EMBED_MODEL)
    chunks = chunk_documents(load_documents(args.data))
    index = build_index(chunks, model)

    if args.query:
        answer(args.query, model, index, chunks, args.k)
    else:
        while True:
            q = input("\nAsk a question (or 'quit'): ").strip()
            if q.lower() in {"quit", "exit", ""}:
                break
            answer(q, model, index, chunks, args.k)


if __name__ == "__main__":
    main()
