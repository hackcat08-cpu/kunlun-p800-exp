import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

base = os.environ.get('BASE_URL', 'http://127.0.0.1:8012')
model = os.environ.get('MODEL_NAME', 'Qwen3.8-27b')


def run(prompt: str, max_tokens: int) -> dict:
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0,
        'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    started = time.monotonic()
    req = urllib.request.Request(
        base + '/v1/chat/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    elapsed = time.monotonic() - started
    usage = result['usage']
    return {
        'elapsed_seconds': round(elapsed, 3),
        'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': usage['completion_tokens'],
        'completion_tokens_per_second': round(
            usage['completion_tokens'] / elapsed, 3
        ),
        'content': result['choices'][0]['message']['content'],
        'finish_reason': result['choices'][0]['finish_reason'],
    }


results = {
    'short': [run('请计算17乘以23，只输出结果。', 16) for _ in range(3)],
    'generation': run(
        '用中文简要说明KV缓存对大模型推理速度的作用，写成一段话。', 128
    ),
}
parallel_started = time.monotonic()
with ThreadPoolExecutor(max_workers=8) as pool:
    parallel = list(
        pool.map(
            lambda i: run(f'只输出数字：{1000 + i}加7等于多少？', 16),
            range(8),
        )
    )
parallel_elapsed = time.monotonic() - parallel_started
results['parallel_8'] = {
    'elapsed_seconds': round(parallel_elapsed, 3),
    'completion_tokens': sum(x['completion_tokens'] for x in parallel),
    'aggregate_completion_tokens_per_second': round(
        sum(x['completion_tokens'] for x in parallel) / parallel_elapsed, 3
    ),
    'contents': [x['content'] for x in parallel],
}
print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
