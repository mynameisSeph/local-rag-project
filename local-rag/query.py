from rag import answer_stream, SYSTEM, build_context, retriever  # noqa: F401  (re-export ให้ bench ใช้)


def ask(question: str):
    sources = []
    for ev, data in answer_stream(question):
        if ev == "token":
            print(data["text"], end="", flush=True)
        elif ev == "sources":
            sources = data
    print("\n\nแหล่งที่มา:")
    for s in sources:
        page = f' หน้า {s["page"]}' if s["page"] is not None else ""
        print(f' [{s["ref"]}] {s["source"]}{page}')


if __name__ == "__main__":
    print("พิมพ์คำถาม (พิมพ์ exit เพื่อออก)")
    while True:
        q = input("\nคำถาม: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        ask(q)
