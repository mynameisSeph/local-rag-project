import os, re, json, uuid, time, secrets, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Security,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import rag
from common import LLM_URL, EMB_URL
from ingest import ingest_file
from summarize import OUTPUT_DIR

DOCS_DIR = Path(os.getenv("DOCS_DIR", "./docs"))
API_KEY = os.getenv("API_KEY", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ALLOWED_EXT = {".pdf", ".txt", ".md"}

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str | None = Security(api_key_header)):
    if API_KEY and not (key and secrets.compare_digest(key.encode(), API_KEY.encode())):
        raise HTTPException(status_code=401, detail="API key ไม่ถูกต้อง")


app = FastAPI(title="Local RAG API", version="1.0.0")
router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_key)])

# ---------- งานเบื้องหลัง (ingest) ----------
executor = ThreadPoolExecutor(max_workers=1)  # ทำทีละไฟล์
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _set(job_id, **kw):
    with JOBS_LOCK:
        JOBS[job_id].update(kw, updated_at=time.time())


def _run_ingest(job_id: str, path: Path, do_summary: bool):
    _set(job_id, status="running", phase="starting")
    try:
        res = ingest_file(
            path,
            vs=rag.store,
            summarize=do_summary,
            on_progress=lambda p: _set(job_id, phase=p),
        )
        _set(job_id, status="done", phase="finished", result=res)
    except Exception as e:
        _set(job_id, status="error", error=str(e))


def _summary_file(name: str) -> Path:
    # ต้องตรงกับวิธีตั้งชื่อใน summarize.py
    return OUTPUT_DIR / f"{re.sub(r'[^\w\-.]+', '_', Path(name).stem)}.json"


# ---------- models ----------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=10)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------- endpoints ----------
@app.get("/health")
def health():
    def ok(url):
        try:
            return requests.get(url + "/health", timeout=3).status_code == 200
        except Exception:
            return False

    llm_ok, emb_ok = ok(LLM_URL), ok(EMB_URL)
    return {
        "status": "ok" if (llm_ok and emb_ok) else "degraded",
        "llm": llm_ok,
        "embed": emb_ok,
    }


@router.post("/ask")
def ask(req: AskRequest):
    try:
        return rag.answer(req.question, req.k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"เรียก llm/embed ไม่สำเร็จ: {e}")


@router.post("/ask/stream")
def ask_stream(req: AskRequest):
    def gen():
        try:
            for ev, data in rag.answer_stream(req.question, req.k):
                yield _sse(ev, data)
        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/documents", status_code=202)
def upload_document(file: UploadFile = File(...), summarize: bool = True):
    name = Path(file.filename or "").name
    if not name or Path(name).suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(400, f"รองรับเฉพาะ {sorted(ALLOWED_EXT)}")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest = DOCS_DIR / name
    tmp = dest.with_name(dest.name + ".part")
    limit, size, too_big = MAX_UPLOAD_MB * 1024 * 1024, 0, False
    with open(tmp, "wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                too_big = True
                break
            f.write(chunk)
    if too_big:
        tmp.unlink(missing_ok=True)
        raise HTTPException(413, f"ไฟล์ใหญ่เกิน {MAX_UPLOAD_MB} MB")
    tmp.replace(dest)

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "file": name,
            "status": "queued",
            "phase": "queued",
            "created_at": time.time(),
            "updated_at": time.time(),
        }
    executor.submit(_run_ingest, job_id, dest, summarize)
    return {"job_id": job_id, "file": name, "status": "queued"}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "ไม่พบงานนี้ (งานหายไปเมื่อรีสตาร์ตเซิร์ฟเวอร์)")
    return job


@router.get("/documents")
def list_documents():
    data = rag.store.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for m in data["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return [
        {"name": n, "chunks": c, "has_summary": _summary_file(n).exists()}
        for n, c in sorted(counts.items())
    ]


@router.get("/documents/{name}/summary")
def get_summary(name: str):
    f = _summary_file(name)
    if not f.exists():
        raise HTTPException(404, "ยังไม่มีสรุปของเอกสารนี้")
    d = json.loads(f.read_text(encoding="utf-8"))
    return {"source": d["source"], "summary": d["summary"], "questions": d["questions"]}


@router.delete("/documents/{name}")
def delete_document(name: str):
    if Path(name).name != name:
        raise HTTPException(400, "ชื่อไฟล์ไม่ถูกต้อง")
    rag.store.delete(where={"source": name})
    (DOCS_DIR / name).unlink(missing_ok=True)
    sf = _summary_file(name)
    for ext in (".json", ".md"):
        sf.with_suffix(ext).unlink(missing_ok=True)
    return {"deleted": name}


app.include_router(router)
