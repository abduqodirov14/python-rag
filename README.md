# AELIS RAG Core

A lightweight, offline-first Retrieval-Augmented Generation (RAG) pipeline built for the AELIS AI system. Designed to run entirely on local hardware — no cloud dependency required.

---

## Overview

This module handles the full knowledge ingestion and retrieval lifecycle:

1. **Chunking** — splits raw knowledge documents into semantically coherent segments
2. **Indexing** — embeds chunks into a persistent local vector store (ChromaDB)
3. **Querying** — retrieves relevant context and constructs a grounded system prompt ready for any LLM backend

The architecture is intentionally decoupled. The retrieval layer is completely independent of the generation layer, meaning you can swap out the LLM (Ollama, OpenAI, Gemini, etc.) without touching the pipeline.

---

## Project Structure

```
python_rag/
├── chunker.py          # Document ingestion & chunking
├── build_chroma.py     # Vector store builder (ChromaDB)
├── query_engine.py     # Semantic search & prompt construction
├── prompting.py        # Strict grounded system prompt template
├── knowledge.json      # Primary knowledge base
├── library/            # Additional knowledge documents
├── output/             # Generated chunk artifacts
│   └── chunks.jsonl
├── storage/            # Persistent vector database
│   └── chroma/
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

**Core dependencies:**

| Package | Purpose |
|---|---|
| `chromadb` | Local vector store |
| `sentence-transformers` | Embedding model |
| `tqdm` | Progress tracking |

---

## Usage

### Step 1 — Chunk the knowledge base

Reads `knowledge.json` and all documents under `library/`, splits them into chunks, and writes output to `output/chunks.jsonl`.

```bash
python python_rag/chunker.py
```

### Step 2 — Build the vector index

Embeds all chunks and stores them in a persistent ChromaDB collection named `aelis_knowledge`.

```bash
python python_rag/build_chroma.py --reset
```

> The `--reset` flag clears and rebuilds the collection from scratch. Omit it for incremental updates.

**Storage path:** `python_rag/storage/chroma`

### Step 3 — Query the knowledge base

Performs semantic search over the vector store and returns a structured JSON response.

```bash
python python_rag/query_engine.py --query "How does AELIS memory work?"
```

**Response includes:**

```json
{
  "answer": "...",
  "sources": ["doc_1", "doc_3"],
  "system_prompt": "You are AELIS. Answer only based on the following context..."
}
```

The `system_prompt` field is ready to be passed directly to any LLM API or local model.

---

## Extending the Pipeline

The generation layer is intentionally not included in this module. You can plug in any backend:

- **Local inference** — [Ollama](https://ollama.com) with Mistral, LLaMA, Gemma
- **Cloud API** — OpenAI, Anthropic, Google Gemini
- **REST endpoint** — wrap `query_engine.py` in a FastAPI service

The chunk/vector pipeline remains untouched regardless of which generation backend you choose.

---

## Design Philosophy

- **Grounded responses only** — the system prompt enforces strict context-awareness. The model is explicitly instructed to say *"I don't know"* rather than hallucinate.
- **Offline-first** — all embedding and retrieval runs locally with no external API calls.
- **Modular** — each stage (chunk → embed → retrieve → prompt) is independently testable and replaceable.

---

## License

Internal use — AELIS AI System.
