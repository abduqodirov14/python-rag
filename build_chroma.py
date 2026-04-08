from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from tqdm import tqdm

from chunker import build_chunks, write_jsonl


def load_or_build_chunks(
    chunks_path: Path,
    knowledge_path: Path,
    library_dir: Path,
    chunk_size: int,
    overlap: int,
):
    if chunks_path.exists():
        rows = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    chunk_records = build_chunks(
        knowledge_path=knowledge_path,
        library_dir=library_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    write_jsonl(chunks_path, chunk_records)
    return [
        {
            "chunk_id": item.chunk_id,
            "source": item.source,
            "source_type": item.source_type,
            "text": item.text,
            "metadata": item.metadata,
        }
        for item in chunk_records
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build persistent ChromaDB collection")
    parser.add_argument(
        "--knowledge",
        type=Path,
        default=Path("frontend/backend/data/knowledge.json"),
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("frontend/backend/data/library"),
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("python_rag/output/chunks.jsonl"),
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("python_rag/storage/chroma"),
    )
    parser.add_argument("--collection", default="aelis_knowledge")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--reset", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_or_build_chunks(
        chunks_path=args.chunks,
        knowledge_path=args.knowledge,
        library_dir=args.library,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    args.persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(args.persist_dir))
    embedding = SentenceTransformerEmbeddingFunction(model_name=args.model)

    if args.reset:
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=args.collection,
        embedding_function=embedding,
        metadata={"description": "AELIS local Chroma knowledge store"},
    )

    existing_count = collection.count()
    if existing_count and args.reset:
        existing_count = 0

    for batch_start in tqdm(range(0, len(rows), args.batch_size), desc="Indexing"):
        batch = rows[batch_start : batch_start + args.batch_size]
        collection.upsert(
            ids=[item["chunk_id"] for item in batch],
            documents=[item["text"] for item in batch],
            metadatas=[
                {
                    **item["metadata"],
                    "source": item["source"],
                    "source_type": item["source_type"],
                }
                for item in batch
            ],
        )

    print(
        json.dumps(
            {
                "ok": True,
                "collection": args.collection,
                "persist_dir": str(args.persist_dir),
                "chunks_indexed": len(rows),
                "embedding_model": args.model,
                "previous_count": existing_count,
                "current_count": collection.count(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
