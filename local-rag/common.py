import os
import requests
from functools import lru_cache
from pythainlp.tokenize import sent_tokenize
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

LLM_URL = os.getenv("LLM_URL", "http://localhost:8080")
EMB_URL = os.getenv("EMB_URL", "http://localhost:8081")


class TokenCounter:
    def __init__(self, base: str):
        self.url = f"{base}/tokenize"

    @lru_cache(maxsize=50_000)
    def __call__(self, text: str) -> int:
        try:
            r = requests.post(self.url, json={"content": text}, timeout=30)
            r.raise_for_status()
            return len(r.json()["tokens"])
        except Exception:
            return len(text) // 2


embed_tokens = TokenCounter(EMB_URL)
llm_tokens = TokenCounter(LLM_URL)


import re

_THAI = re.compile(r"[\u0E00-\u0E7F]")


def _sentences(text: str) -> list[str]:
    thai = len(_THAI.findall(text))
    if thai >= 0.2 * max(len(text), 1):
        return [s.strip() for s in sent_tokenize(text, engine="crfcut") if s.strip()]
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _shrink(piece: str, max_tokens: int) -> list[str]:
    """ถ้าก้อนยาวเกิน max_tokens ให้ผ่าครึ่ง (ตามบรรทัดก่อน แล้วตามตัวอักษร)"""
    if embed_tokens(piece) <= max_tokens:
        return [piece]
    lines = piece.split("\n")
    if len(lines) > 1:
        mid = len(lines) // 2
        return _shrink("\n".join(lines[:mid]), max_tokens) + _shrink(
            "\n".join(lines[mid:]), max_tokens
        )
    mid = len(piece) // 2
    if mid == 0:
        return [piece]
    return _shrink(piece[:mid], max_tokens) + _shrink(piece[mid:], max_tokens)


def split_thai(text: str, max_tokens=300, overlap_sents=1) -> list[str]:
    units = []
    for s in _sentences(text):
        units.extend(_shrink(s, max_tokens))
    chunks, cur, cur_tok = [], [], 0
    for s in units:
        t = embed_tokens(s)
        if cur and cur_tok + t > max_tokens:
            chunks.append("\n".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents else []
            cur_tok = sum(embed_tokens(x) for x in cur)
        cur.append(s)
        cur_tok += t
    if cur:
        chunks.append("\n".join(cur))
    return chunks


embeddings = OpenAIEmbeddings(
    base_url=f"{EMB_URL}/v1",
    api_key="none",
    model="bge-m3",
    check_embedding_ctx_length=False,
    chunk_size=16,
    timeout=120,
    max_retries=3,
)

llm = ChatOpenAI(
    base_url=f"{LLM_URL}/v1",
    api_key="none",
    model="local-model",
    temperature=0,
    max_tokens=700,
    timeout=180,
    max_retries=2,
)


def get_store() -> Chroma:
    return Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        persist_directory=os.getenv("CHROMA_DIR", "./chroma_db"),
        collection_metadata={"hnsw:space": "cosine"},
    )
