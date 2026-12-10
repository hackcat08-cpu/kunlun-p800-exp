#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p long-context/tp-checkpoints
opts=()
if [[ "${TP_SCRIPT:-}" == tp_server.py ]]; then opts=(-p "127.0.0.1:${TP_PORT:-8063}:8063" -e QWEN4_LONG_CONTEXT=1048576); fi
exec docker run -d "${opts[@]}" --name "${TP_JOB_NAME:-qwen4-real256k-tp-native}" --runtime xpu --network bridge --shm-size 8g \
 --device=/dev/xpu4:/dev/xpu0 --device=/dev/xpu5:/dev/xpu1 --device=/dev/xpu6:/dev/xpu2 --device=/dev/xpu7:/dev/xpu3 \
 --device=/dev/xpuctrl:/dev/xpuctrl -e XPU_VISIBLE_DEVICES=0,1,2,3 \
 -e XMLIR_FORCE_USE_XPU_GRAPH=1 -e XMLIR_ENABLE_MOCK_TORCH_COMPILE=true -e XPU_USE_DEFAULT_CTX=1 \
 -e NCCL_SOCKET_IFNAME=eth0 -e BKCL_SOCKET_IFNAME=eth0 -e PYTHONUTF8=1 \
 -e TP_GDN -e TP_RESIDENT -e TP_EXPERT_DUAL -e TP_NATIVE_PREFIX -e TP_PREWARM -e TP_CHECK_KV -e TP_PIN_NUMA -e TP_MOE_MERGE -e TP_OVERLAP_COMMIT -e TP_BF16_QSA -e TP_DEPTH -e TP_DRAFT_SHARD -e TP_DRAFT_QUANT -e TP_SKIP_SEED -e TP_REAL_SWEEP -e TP_VOCAB -e TP_REPLICATE_MIX -e TP_SWEEP -e QSA_WARM_VERIFY -e QSA_COMPILED=1 -e QSA_COMMIT_GRAPH=1 -e DRAFT_WINDOW=512 -e QWEN4_INT8_TARGET=1 -e QWEN4_TP_MTP=1 -e QWEN4_MTP_DEPTH=5 -e QWEN4_INT8_DRAFT=1 -e QWEN4_REFRESH_DRAFT=1 \
 -e QWEN4_FUSED_MOE=1 -e PYTHONPATH=/bench:/task:/task/deps-wheel -e HF_HUB_OFFLINE=1 \
 -v "$PWD:/task:ro" -v "$PWD/long-context:/bench:ro" -v "$PWD/long-context/tp-checkpoints:/out" -v "${MODEL_DIR:-/srv/models/Qwen4-35B-A3B}:/model:ro" \
 --entrypoint /opt/vllm_kunlun/bin/torchrun "${P800_IMAGE:-p800/vllm-kunlun-ab:2d0d262}" \
 --master-addr=127.0.0.1 --master-port=29686 --nproc-per-node=4 "/bench/${TP_SCRIPT:-tp_decode.py}"
