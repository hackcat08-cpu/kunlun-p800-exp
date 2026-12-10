import json
import os
import time
import urllib.error
import urllib.request


base = os.environ.get('BASE_URL', 'http://127.0.0.1:8012')
model = os.environ.get('MODEL_NAME', 'Qwen3.8-27b')
record_count = int(os.environ.get('RECORD_COUNT', '18000'))
filler = ''.join(
    f'记录{i}：这是用于长上下文测试的普通信息。\n'
    for i in range(record_count)
)

payload = {
    'model': model,
    'messages': [
        {
            'role': 'user',
            'content': (
                '关键验证码是739251，请记住。\n'
                + filler
                + '\n问题：开头的关键验证码是什么？只输出数字。'
            ),
        }
    ],
    'temperature': 0,
    'max_tokens': 16,
    'chat_template_kwargs': {'enable_thinking': False},
}

request = urllib.request.Request(
    base + '/v1/chat/completions',
    data=json.dumps(payload).encode(),
    headers={'Content-Type': 'application/json'},
)
started = time.monotonic()
try:
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
except urllib.error.HTTPError as error:
    print(error.read().decode(), flush=True)
    raise
elapsed = time.monotonic() - started

print(
    json.dumps(
        {
            'elapsed_seconds': round(elapsed, 3),
            'prompt_tokens': result['usage']['prompt_tokens'],
            'completion_tokens': result['usage']['completion_tokens'],
            'content': result['choices'][0]['message']['content'],
            'finish_reason': result['choices'][0]['finish_reason'],
        },
        ensure_ascii=False,
        indent=2,
    ),
    flush=True,
)
