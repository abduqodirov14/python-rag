from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator


SUPPORTED_LIBRARY_EXTENSIONS = {".txt", ".md", ".markdown"}


@dataclass
class ChunkRecord:
    chunk_id: str
    source: str
    source_type: str
    text: str
    metadata: dict


def normalize_text(text: str) -> str:
    return " ".join(text.replace("\r", "\n").split())


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            boundary = normalized.rfind(". ", start, end)
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)

    return chunks


def iter_knowledge_documents(knowledge_path: Path) -> Iterator[tuple[str, str, str, dict]]:
    if not knowledge_path.exists():
        return

    payload = json.loads(knowledge_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return

    for index, item in enumerate(payload, start=1):
        answer = str(item.get("answer", "")).strip()
        if not answer:
            continue

        subject_id = str(item.get("subjectId", "general")).strip() or "general"
        keywords = [str(value).strip() for value in item.get("keywords", []) if str(value).strip()]
        source = f"knowledge:{subject_id}:{index}"
        metadata = {
            "subject_id": subject_id,
            "keywords": keywords,
            "priority": item.get("priority", 5),
        }
        yield source, "knowledge", answer, metadata


def iter_library_documents(library_dir: Path) -> Iterator[tuple[str, str, str, dict]]:
    if not library_dir.exists():
        return

    for file_path in sorted(library_dir.rglob("*")):
        if file_path.suffix.lower() not in SUPPORTED_LIBRARY_EXTENSIONS:
            continue

        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue

        source = f"library:{file_path.relative_to(library_dir).as_posix()}"
        metadata = {
            "file_name": file_path.name,
            "relative_path": file_path.relative_to(library_dir).as_posix(),
        }
        yield source, "library", text, metadata


def build_chunks(
    knowledge_path: Path,
    library_dir: Path,
    chunk_size: int,
    overlap: int,
) -> list[ChunkRecord]:
    rows: list[ChunkRecord] = []
    source_iterables: Iterable[tuple[str, str, str, dict]]
    source_iterables = list(iter_knowledge_documents(knowledge_path)) + list(
        iter_library_documents(library_dir)
    )

    for source, source_type, text, metadata in source_iterables:
        parts = split_text(text, chunk_size=chunk_size, overlap=overlap)
        for index, part in enumerate(parts, start=1):
            rows.append(
                ChunkRecord(
                    chunk_id=f"{source}#chunk-{index}",
                    source=source,
                    source_type=source_type,
                    text=part,
                    metadata={**metadata, "chunk_index": index},
                )
            )

    return rows


def write_jsonl(output_path: Path, rows: list[ChunkRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AELIS data chunker")
    parser.add_argument(
        "--knowledge",
        type=Path,
        default=Path("frontend/backend/data/knowledge.json"),
        help="Path to knowledge.json",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("frontend/backend/data/library"),
        help="Directory with txt/md files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("python_rag/output/chunks.jsonl"),
        help="Output JSONL file",
    )
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_chunks(
        knowledge_path=args.knowledge,
        library_dir=args.library,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    write_jsonl(args.output, rows)
    print(
        json.dumps(
            {
                "ok": True,
                "chunks_written": len(rows),
                "output": str(args.output),
                "chunk_size": args.chunk_size,
                "overlap": args.overlap,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
