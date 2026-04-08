# AELIS Python RAG Toolkit

Bu papka noutbukning o'zida ishlatish uchun tayyorlangan alohida AI-core qatlam.
Maqsad: ma'lumotni chunklash, local vector bazaga indekslash va qat'iy grounded prompt bilan query qilish.

## Nima bor

- `chunker.py`: `knowledge.json` va `library/` papkasini chunklarga bo'ladi.
- `build_chroma.py`: chunklarni persistent ChromaDB collection ichiga yozadi.
- `query_engine.py`: collectiondan qidiradi va grounded prompt bilan javob skeletini chiqaradi.
- `prompting.py`: "bilmayman" qoidali qat'iy system prompt.

## Tavsiya etilgan install

```bash
pip install -r python_rag/requirements.txt
```

Asosiy 3 ta kutubxona:

1. `chromadb`
2. `sentence-transformers`
3. `tqdm`

## 1. Chunk tayyorlash

```bash
python python_rag/chunker.py
```

Output:

`python_rag/output/chunks.jsonl`

## 2. Chroma collection qurish

```bash
python python_rag/build_chroma.py --reset
```

Collection default:

`aelis_knowledge`

Persist papka:

`python_rag/storage/chroma`

## 3. Query qilish

```bash
python python_rag/query_engine.py --query "AELIS memory qanday ishlaydi?"
```

Bu command sizga quyidagilarni JSON ko'rinishida beradi:

- retrieval asosidagi javob
- topilgan source'lar
- keyin local LLM yoki API'ga uzatish mumkin bo'lgan grounded `system_prompt`

## Keyingi bosqich

PC kelganda shu qatlamga quyidagilardan bittasini ulaysiz:

- Ollama local model
- OpenAI API
- FastAPI query endpoint

Shunda hozirgi chunk/vector pipeline'ni o'zgartirmasdan faqat generation qatlamini almashtirasiz.
