#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-p800/transformer-jupyter:torch29}
NAME=${NAME:-transformer-lab}
HOST_PORT=${HOST_PORT:-8888}
DEVICE=${DEVICE:-/dev/xpu1}
LAB_ROOT=${LAB_ROOT:-/srv/p800/transformer-lab}
TOKEN_FILE=${TOKEN_FILE:-$LAB_ROOT/.jupyter_token}
CERT_FILE=${CERT_FILE:-$LAB_ROOT/.jupyter.crt}
KEY_FILE=${KEY_FILE:-$LAB_ROOT/.jupyter.key}

mkdir -p "$LAB_ROOT/workspace" "$LAB_ROOT/hf_cache"
if [[ ! -s "$TOKEN_FILE" ]]; then
  umask 077
  openssl rand -hex 24 > "$TOKEN_FILE"
fi
if [[ ! -s "$CERT_FILE" || ! -s "$KEY_FILE" ]]; then
  umask 077
  openssl req -x509 -newkey rsa:3072 -nodes \
    -keyout "$KEY_FILE" \
    -out "$CERT_FILE" \
    -sha256 -days 3650 \
    -subj "/CN=127.0.0.1" \
    -addext "subjectAltName=IP:127.0.0.1"
fi

if docker container inspect "$NAME" >/dev/null 2>&1; then
  docker rm -f "$NAME"
fi

exec docker run -d \
  --name "$NAME" \
  --hostname "$NAME" \
  --restart unless-stopped \
  --runtime=xpu \
  --device="$DEVICE":/dev/xpu0 \
  --device=/dev/xpuctrl:/dev/xpuctrl \
  -e XPU_VISIBLE_DEVICES=0 \
  -e XPU_USE_DEFAULT_CTX=1 \
  -e XMLIR_CUDNN_ENABLED=1 \
  -e XMLIR_ENABLE_MOCK_TORCH_COMPILE=true \
  -e XFT_USE_FAST_SWIGLU=1 \
  -e FAST_RANDOM_SAMPLE=1 \
  -e LD_LIBRARY_PATH=/opt/vllm_kunlun/lib:/opt/vllm_kunlun/lib64:/lib/x86_64-linux-gnu/:/usr/local/xcudart/lib/ \
  -e HF_HOME=/root/.cache/huggingface \
  -e TOKENIZERS_PARALLELISM=false \
  -p "$HOST_PORT":8888 \
  --shm-size=16g \
  --log-opt max-size=20m \
  --log-opt max-file=3 \
  -v "$LAB_ROOT/workspace":/workspace \
  -v "$LAB_ROOT/hf_cache":/root/.cache/huggingface \
  -v "$TOKEN_FILE":/run/secrets/jupyter_token:ro \
  -v "$CERT_FILE":/run/secrets/jupyter.crt:ro \
  -v "$KEY_FILE":/run/secrets/jupyter.key:ro \
  "$IMAGE" bash -lc \
  'exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.root_dir=/workspace --ServerApp.allow_remote_access=True --ServerApp.certfile=/run/secrets/jupyter.crt --ServerApp.keyfile=/run/secrets/jupyter.key --ServerApp.token="$(cat /run/secrets/jupyter_token)"'
