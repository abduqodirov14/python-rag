from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb

from prompting import build_grounded_system_prompt


def tokenize(text: str) -> list[str]:
    cleaned = "".join(char if char.isalnum() or char.isspace() else " " for char in text.lower())
    return [token for token in cleaned.split() if len(token) >= 2]


def compose_retrieval_answer(query: str, documents: list[str]) -> str:
    if not documents:
        return "Bilmayman. Vector bazada bu savol uchun yetarli context topilmadi."

    query_tokens = set(tokenize(query))
    scored_sentences: list[tuple[float, str]] = []

    for document in documents:
        for sentence in document.replace("\r", " ").split(". "):
            normalized = sentence.strip()
            if len(normalized) < 20:
                continue

            overlap = sum(1 for token in tokenize(normalized) if token in query_tokens)
            score = overlap + min(len(normalized) / 220, 1)
            scored_sentences.append((score, normalized))

    ranked = [text for _, text in sorted(scored_sentences, reverse=True) if text]
    unique_ranked: list[str] = []
    for sentence in ranked:
        if sentence not in unique_ranked:
            unique_ranked.append(sentence)
        if len(unique_ranked) == 3:
            break

    if not unique_ranked:
        return "Bilmayman. Relevant chunk topildi, lekin unda savolni yopadigan aniq gap yo'q."

    if len(unique_ranked) == 1:
        return unique_ranked[0]

    return "Topilgan contextga ko'ra:\n- " + "\n- ".join(unique_ranked)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query local Chroma collection")
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("python_rag/storage/chroma"),
    )
    parser.add_argument("--collection", default="aelis_knowledge")
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = chromadb.PersistentClient(path=str(args.persist_dir))
    try:
        collection = client.get_collection(name=args.collection)
    except Exception:
        print(
            json.dumps(
                {
                    "ok": False,
                    "message": "Collection topilmadi. Avval build_chroma.py ni ishga tushiring.",
                    "collection": args.collection,
                    "persist_dir": str(args.persist_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    result = collection.query(query_texts=[args.query], n_results=max(1, args.top_k))
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]

    context = "\n\n".join(
        f"Kontekst {index + 1}: {document}" for index, document in enumerate(documents)
    )
    answer = compose_retrieval_answer(args.query, documents)
    system_prompt = build_grounded_system_prompt(args.query, context)

    print(
        json.dumps(
            {
                "ok": True,
                "query": args.query,
                "answer": answer,
                "sources": [
                    metadata.get("source")
                    for metadata in metadatas
                    if isinstance(metadata, dict) and metadata.get("source")
                ],
                "system_prompt": system_prompt,
                "top_k": args.top_k,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
