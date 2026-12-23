import os, re, unicodedata, hashlib
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from common import get_store, split_thai, embed_tokens
from summarize import summarize_document


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs = PyMuPDFLoader(str(path)).load()
    elif suffix in {".txt", ".md"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        return []
    out = []
    for d in docs:
        d.page_content = clean(d.page_content)
        if len(d.page_content) < 20:
            print(f"ข้าม (ข้อความว่าง): {path.name} หน้า {d.metadata.get('page')}")
            continue
        d.metadata["source"] = path.name
        out.append(d)
    return out


def to_chunks(docs):
    chunks = []
    for d in docs:
        for i, c in enumerate(split_thai(d.page_content, max_tokens=300)):
            meta = {**d.metadata, "chunk": i, "tokens": embed_tokens(c)}
            chunks.append(Document(page_content=c, metadata=meta))
    return chunks


def chunk_id(c: Document) -> str:
    key = f"{c.metadata['source']}|{c.metadata.get('page')}|{c.metadata['chunk']}|{c.page_content}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def ingest_file(
    path: Path, vs=None, summarize=True, batch=64, on_progress=None
) -> dict:
    prog = on_progress or (lambda p: None)
    vs = vs or get_store()

    prog("loading")
    docs = load_file(path)
    if not docs:
        return {
            "source": path.name,
            "chunks": 0,
            "summarized": False,
            "note": "ไม่พบข้อความที่อ่านได้ (ชนิดไฟล์ไม่รองรับ หรือเป็น PDF สแกน)",
        }

    prog("chunking")
    chunks = to_chunks(docs)

    try:
        vs.delete(where={"source": path.name})
    except Exception as e:
        print(f"ลบของเก่าไม่สำเร็จ ({path.name}): {e}")

    for i in range(0, len(chunks), batch):
        prog(f"embedding {min(i + batch, len(chunks))}/{len(chunks)}")
        part = chunks[i : i + batch]
        vs.add_documents(part, ids=[chunk_id(c) for c in part])
    print(f"{path.name}: {len(chunks)} chunks")

    result = {"source": path.name, "chunks": len(chunks), "summarized": False}
    if summarize and os.getenv("SUMMARIZE", "1") == "1":
        prog("summarizing")
        result["summarized"] = summarize_document(path.name, chunks) is not None
        print(result)
    return result


def ingest(folder="./docs"):
    vs = get_store()
    for path in sorted(Path(folder).glob("**/*")):
        if path.is_file():
            ingest_file(path, vs=vs)


if __name__ == "__main__":
    ingest()
