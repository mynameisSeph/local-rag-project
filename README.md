# local-rag-project

# set environment
cd ~/backend-rag/local-rag
conda deactivate
source venv/bin/activate

# เทอร์มินัล 1
~/backend-rag/llama.cpp/build/bin/llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --port 8080 -c 8192 -np 1 -ngl 99 --no-mmproj --reasoning off

# เทอร์มินัล 2
~/backend-rag/llama.cpp/build/bin/llama-server -hf ggml-org/bge-m3-Q8_0-GGUF \
  --embeddings --port 8081 -c 2048 -ub 2048 -ngl 99

###### api ######
python api

###### ###### ###### ######

###### non api ######
# make output file [.output/src/_output.txt]
python ingest.py [file on docs folder]

# ask 
python query.py

# compare score 
python compare_score.py

###### ###### ###### ######