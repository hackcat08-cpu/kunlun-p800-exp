set -eu
cd /srv/p800/qwen4-p800/real256k-v1
while pgrep -f '^python3 -u bench_http.py$' >/dev/null; do sleep 15; done
bash launch.sh qwen4-real256k-pass1 prefill_driver.py
