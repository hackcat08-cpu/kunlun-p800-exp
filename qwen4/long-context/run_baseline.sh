set -eu
cd /srv/p800/qwen4-p800/real256k-v1
docker exec -i qwen4-35b-xpu4-long-fast /opt/vllm_kunlun/bin/python - < make_prompt.py > manifest.json
docker cp qwen4-35b-xpu4-long-fast:/tmp/q4-real256k-request.json request.json
python3 -u bench_http.py > baseline.log 2>&1
