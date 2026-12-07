#!/bin/bash
VLLM=~/scratch/vllm-env/bin/vllm
PY=~/scratch/repairjudge-venv/bin/python
export HF_HOME=~/scratch/hf_cache
export VLLM_CACHE_ROOT=~/scratch/cache/vllm
export TRITON_CACHE_DIR=~/scratch/cache/triton
export TORCHINDUCTOR_CACHE_DIR=~/scratch/cache/inductor
export LOCAL_API_URL=http://localhost:11434/v1/chat/completions
cd ~/scratch/RepairJudge/code

for COND in dialogue gold; do
  FLAG=""; [ "$COND" = gold ] && FLAG="--gold"
  for entry in \
    "meta-llama/Llama-3.1-8B-Instruct llama3.1:8b llama3.1-8b" \
    "meta-llama/Llama-3.2-3B-Instruct llama3.2:3b llama3.2-3b" \
    "google/gemma-3-4b-it gemma3:4b gemma3-4b" \
    "mistralai/Mistral-7B-Instruct-v0.3 mistral:7b mistral-7b" \
    "Qwen/Qwen2.5-7B-Instruct qwen2.5:7b qwen2.5-7b"; do
    read -r HF TAG NAME <<< "$entry"
    $VLLM serve "$HF" --served-model-name "$TAG" --port 11434 --max-model-len 16384 \
      > ~/scratch/vllm_${NAME}_${COND}.log 2>&1 &
    until curl -s localhost:11434/health > /dev/null; do sleep 10; done
    $PY matches.py --judges "$NAME" --resume $FLAG --max-tokens 4096 \
      --matches-out ../outputs/judge/matches_${COND}.json \
      --metrics-out ../outputs/judge/metrics_${COND}.json
    pkill -f "vllm serve"; sleep 15
  done
done
