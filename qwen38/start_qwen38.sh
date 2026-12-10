#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-/models/Swift-Qwen3.8-27b}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.8-27b}
PORT=${PORT:-8000}

# accept qwen xhigh reasoning_effort at OpenAI protocol layer (0.15.1 路径可能不同, 失败不影响启动)
sed -i 's/reasoning_effort: Literal\["low", "medium", "high"\]/reasoning_effort: Literal["low", "medium", "high", "xhigh"]/' /opt/vllm_kunlun/lib/python3.10/site-packages/vllm/entrypoints/openai/chat_completion/protocol.py || true

# anti-fragmentation allocator for long-context activation spikes
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --port "$PORT" \
  --dtype float16 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --chat-template /opt/chat_template_qwen38.jinja \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
