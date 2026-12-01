# Naive Vector RAG

A minimal, end-to-end **Retrieval-Augmented Generation** pipeline using dense embeddings and a FAISS vector index.

## Approach
1. **Load** `.txt` / `.pdf` files from `data/`.
2. **Chunk** each document into overlapping windows (120 words, 30-word overlap).
3. **Embed** chunks with `all-MiniLM-L6-v2` (Sentence-Transformers).
4. **Index** vectors in FAISS (`IndexFlatIP` on normalised vectors = cosine similarity).
5. **Retrieve** the top-k chunks most similar to the question.
6. **Generate** an answer with Claude (Anthropic API) using only the retrieved context, with source citations.

```
Question -> embed -> FAISS top-k -> prompt(context + question) -> LLM -> answer
```

## Document collection
`data/` holds 5 short articles (Transformers, vector databases, RAG overview, hybrid search, evaluation). Drop your own `.txt` or `.pdf` files in `data/` to use another collection.

## Dependencies
Python 3.9+, `sentence-transformers`, `faiss-cpu`, `numpy`, `pypdf`, `anthropic` (see `requirements.txt`).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key   # Windows PowerShell: $env:ANTHROPIC_API_KEY="your_key"
```
The API key is optional: without it the script still runs retrieval and prints the best passage instead of an LLM-written answer.

## Run
```bash
python rag_naive.py --query "Why does RAG reduce hallucinations?"
python rag_naive.py            # interactive mode
python rag_naive.py --k 5 --data my_docs
```

## Example output
Shows the retrieved chunks with similarity scores, followed by the generated answer.

## Limitations
Pure dense retrieval can miss exact keywords and has no reranking step, which is what the companion repo (hybrid-rerank-rag) improves on.
