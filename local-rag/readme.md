# เปิดเซิร์ฟเวอร์โมเดลทุกครั้งที่เปิดเครื่อง (ถ้าหยุดไป)
cd ~/backend-rag/local-rag
docker compose up -d llm embed api

# ใส่เอกสารใหม่ใน docs/ แล้ว
docker compose run --rm app python ingest.py

# ถาม-ตอบ
docker compose run --rm app python query.py

# api
docker compose run --rm app python api.py

# หยุดเมื่อไม่ใช้ เพื่อคืน VRAM และ RAM
docker compose stop llm embed api

# เทอร์มินัล 1
~/backend-rag/llama.cpp/build/bin/llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --port 8080 -c 8192 -np 1 -ngl 99 --no-mmproj --reasoning off

# เทอร์มินัล 2
~/backend-rag/llama.cpp/build/bin/llama-server -hf ggml-org/bge-m3-Q8_0-GGUF \
  --embeddings --port 8081 -c 2048 -ub 2048 -ngl 99

python compare_score.py a.txt b.txt
python compare_score.py a.txt b.txt --task prompt.txt   # ใส่ prompt ต้นฉบับด้วย (ช่วยให้โมเดลเข้าใจบริบท)
python compare_score.py a.txt b.txt --raw               # ดูคำตอบดิบของโมเดลเวลา parse ไม่ผ่าน
python compare_score.py a.txt b.txt --json              # ผลเป็น JSON