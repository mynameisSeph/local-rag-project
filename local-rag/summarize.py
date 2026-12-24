import os, re, json, time, hashlib
from pathlib import Path
from common import llm, llm_tokens

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs"))
GROUP_TOKENS = int(os.getenv("SUMMARY_GROUP_TOKENS", "4500"))  # token ต่อกลุ่ม
MAX_GROUPS = int(
    os.getenv("SUMMARY_MAX_GROUPS", "40")
)  # เพดานจำนวนกลุ่ม (กันเอกสารยาวมาก)
N_QUESTIONS = int(os.getenv("N_QUESTIONS", "6"))
FORCE = os.getenv("FORCE_SUMMARY", "0") == "1"

MAP_SYSTEM = """คุณคือผู้ช่วยสรุปเอกสาร
สรุปเนื้อหาที่ให้เป็นภาษาไทย 5-8 บรรทัด
- เก็บแนวคิดหลัก คำนิยาม ข้อสรุป และตัวเลขสำคัญ
- คงศัพท์เทคนิคเป็นภาษาอังกฤษ
- ใช้เฉพาะข้อมูลในเนื้อหาที่ให้ ห้ามเพิ่มข้อมูลจากความรู้ภายนอก
- ตอบเฉพาะสรุป ไม่ต้องมีคำนำ"""

REDUCE_SYSTEM = """คุณคือผู้ช่วยสรุปเอกสาร ด้านล่างคือสรุปย่อยของแต่ละส่วนในเอกสารเดียวกัน
รวมเป็นสรุปเดียวเป็นภาษาไทย กระชับ ไม่ซ้ำซ้อน เรียงตามลำดับเนื้อหา คงป้ายช่วงหน้า (ถ้ามี)
ใช้เฉพาะข้อมูลที่ให้ ห้ามเพิ่มข้อมูลใหม่"""

FINAL_SYSTEM = """คุณคือผู้ช่วยสรุปเอกสาร ด้านล่างคือสรุปย่อยของแต่ละส่วนในเอกสารเดียวกัน
เขียนสรุปเอกสารฉบับสมบูรณ์เป็นภาษาไทยตามรูปแบบนี้
ภาพรวม: 1 ย่อหน้า ระบุว่าเอกสารเกี่ยวกับอะไร
ประเด็นสำคัญ: 5-8 ข้อ ขึ้นต้นแต่ละข้อด้วย "- "
ขอบเขต: 1-2 ประโยค ว่าเอกสารครอบคลุมเรื่องใดบ้าง
ใช้เฉพาะข้อมูลที่ให้ ห้ามเพิ่มข้อมูลใหม่ คงศัพท์เทคนิคเป็นภาษาอังกฤษ"""

Q_SYSTEM = """คุณคือผู้ช่วยที่ตั้งคำถามเชิงวิพากษ์ (critical questions)
จากสรุปเอกสารที่ให้ สร้างคำถาม {n} ข้อ ที่ต้องอาศัยการวิเคราะห์ ประเมิน หรือเปรียบเทียบ ไม่ใช่คำถามที่ตอบได้ด้วยการท่องจำ
ตัวอย่างมุมมอง: สมมติฐานที่ซ่อนอยู่ ข้อแลกเปลี่ยน (trade-off) ข้อจำกัด กรณีที่ใช้ไม่ได้ หลักฐานที่ต้องการ ผลกระทบ ทางเลือกอื่น
- คำถามต้องเกี่ยวกับเนื้อหาในสรุป
- เขียนเป็นภาษาไทย คงศัพท์เทคนิคเป็นภาษาอังกฤษ
- ตอบเป็นรายการเลข "1. ... 2. ..." เท่านั้น ข้อละ 1 บรรทัด ไม่ต้องมีคำอธิบายเพิ่ม"""


def _call(system, user, max_tokens=500, retries=2):
    for attempt in range(retries + 1):
        try:
            res = llm.bind(max_tokens=max_tokens).invoke(
                [("system", system), ("human", user)]
            )
            text = re.sub(
                r"<think>.*?</think>", "", res.content or "", flags=re.S
            ).strip()
            if text:
                return text
        except Exception as e:
            print(f"  LLM error (ครั้งที่ {attempt + 1}): {e}")
            time.sleep(2)
    return ""


def _pack(items, budget, size):
    groups, cur, used = [], [], 0
    for it in items:
        t = size(it)
        if cur and used + t > budget:
            groups.append(cur)
            cur, used = [], 0
        cur.append(it)
        used += t
    if cur:
        groups.append(cur)
    return groups


def _pages(chunks):
    pages = [c.metadata["page"] for c in chunks if c.metadata.get("page") is not None]
    if not pages:
        return ""
    a, b = min(pages) + 1, max(pages) + 1
    return f"[หน้า {a}-{b}] " if a != b else f"[หน้า {a}] "


def _reduce(parts, budget):
    while sum(llm_tokens(p) for p in parts) > budget and len(parts) > 1:
        batches = _pack(parts, budget, llm_tokens)
        if len(batches) >= len(parts):
            break
        parts = [
            _call(REDUCE_SYSTEM, "\n\n".join(b), 500) or "\n".join(b) for b in batches
        ]
    return parts


def _parse_questions(text):
    qs = []
    for line in text.splitlines():
        m = re.match(r"\s*(?:\d+[.)]|[-•*])\s*(.+)", line)
        if m:
            qs.append(m.group(1).strip().strip("*").strip())
    return qs[:N_QUESTIONS]


def summarize_document(name, chunks):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_name = "_output"
    sub_path = Path(f"{OUTPUT_DIR}/src")
    jpath = Path(f"{sub_path}/{file_name}.json")

    body = "".join(c.page_content for c in chunks)
    h = hashlib.sha1(
        f"{GROUP_TOKENS}|{MAX_GROUPS}|{N_QUESTIONS}|{body}".encode("utf-8")
    ).hexdigest()
    if jpath.exists() and not FORCE:
        try:
            old = json.loads(jpath.read_text(encoding="utf-8"))
            if old.get("hash") == h:
                print(f"  สรุปเดิมยังใช้ได้ ข้าม ({jpath.name})")
                return old
        except Exception:
            pass

    t0 = time.time()
    groups = _pack(chunks, GROUP_TOKENS, lambda c: llm_tokens(c.page_content))
    total = len(groups)
    if total > MAX_GROUPS:
        idx = sorted(
            {round(i * (total - 1) / max(MAX_GROUPS - 1, 1)) for i in range(MAX_GROUPS)}
        )
        groups = [groups[i] for i in idx]
        print(f"  เอกสารยาว: สุ่มสรุป {len(groups)} จาก {total} ส่วน (กระจายทั่วเอกสาร)")

    partials = []
    for i, g in enumerate(groups, 1):
        s = _call(MAP_SYSTEM, "\n".join(c.page_content for c in g), 400)
        print(f"  สรุปส่วน {i}/{len(groups)}")
        if s:
            partials.append(_pages(g) + s)
    if not partials:
        print("  สรุปไม่สำเร็จ (LLM ไม่ตอบ)")
        return None

    print(f"partials:  {partials})")
    parts = _reduce(partials, GROUP_TOKENS)
    print(f"part : {parts}")
    print(f"FINAL_SYSTEM : {FINAL_SYSTEM} + {'\n\n'.join(parts)}")
    summary = _call(FINAL_SYSTEM, "\n\n".join(parts), 900) or "\n\n".join(parts)

    questions = _parse_questions(_call(Q_SYSTEM.format(n=N_QUESTIONS), summary, 600))

    result = {
        "source": name,
        "hash": h,
        "groups_used": len(groups),
        "groups_total": total,
        "summary": summary,
        "questions": questions,
    }

    # print(result)

    jpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"# สรุปเอกสาร: {name}\n\n{summary}\n\n## คำถามเชิงวิพากษ์\n\n"
    md += "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1)) + "\n"
    (sub_path / f"{file_name}.txt").write_text(md, encoding="utf-8")

    print(f"\n===== สรุป: {name} (ใช้เวลา {time.time() - t0:.0f} วินาที) =====")
    print(summary)
    print("\n----- คำถามเชิงวิพากษ์ -----")
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q}")
    print()
    return result
