#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-registry.example.invalid/p800/vllm-kunlun:v0.15.1.0429}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${NAME:-qwen38-opt}
HOST_PORT=${HOST_PORT:-8012}
DEVICE0=${DEVICE0:-/dev/xpu2}
DEVICE1=${DEVICE1:-/dev/xpu3}

if docker container inspect "$NAME" >/dev/null 2>&1; then
  docker rm -f "$NAME"
fi

exec docker run -d \
  --name "$NAME" \
  --hostname "$NAME" \
  --restart unless-stopped \
  --runtime=xpu \
  --device="$DEVICE0":/dev/xpu0 \
  --device="$DEVICE1":/dev/xpu1 \
  --device=/dev/xpuctrl:/dev/xpuctrl \
  --network=bridge \
  -p "$HOST_PORT":8000 \
  --shm-size=32g \
  --log-opt max-size=50m \
  --log-opt max-file=5 \
  -v /srv/models:/models \
  -v "$SCRIPT_DIR/start_qwen38.sh:/opt/start_qwen38.sh:ro" \
  -v "$SCRIPT_DIR/chat_template_qwen38.jinja:/opt/chat_template_qwen38.jinja:ro" \
  -e USE_ORI_ROPE=1 \
  -e FUSED_QK_ROPE_OP=0 \
  -e XPU_VISIBLE_DEVICES=0,1 \
  -e XFT_USE_FAST_SWIGLU=1 \
  -e XPU_USE_FAST_SWIGLU=1 \
  -e XPU_USE_DEFAULT_CTX=1 \
  -e XMLIR_FORCE_USE_XPU_GRAPH=1 \
  -e XPU_USE_MOE_SORTED_THRES=128 \
  -e VLLM_USE_V1=1 \
  -e XMLIR_CUDNN_ENABLED=1 \
  -e XMLIR_ENABLE_MOCK_TORCH_COMPILE=true \
  -e FAST_RANDOM_SAMPLE=1 \
  -e TZ=Asia/Shanghai \
  -e LANG=en_US.UTF-8 \
  -e LANGUAGE=en_US:en \
  -e TERM=xterm-256color \
  -e LD_LIBRARY_PATH=/opt/vllm_kunlun/lib:/opt/vllm_kunlun/lib64:/lib/x86_64-linux-gnu/:/opt/vllm_kunlun/xcudart/lib/ \
  "$IMAGE" bash /opt/start_qwen38.sh
