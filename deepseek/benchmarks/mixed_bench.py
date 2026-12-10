import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request


ROOT = Path(__file__).resolve().parent
DOCUMENT = json.loads(Path('/var/tmp/prefix32k-loya01fs/input.json').read_text())['document']
SHORT_SYSTEM = 'You are testing a queue. Follow the last instruction.\n' + '\n'.join(
    'Checklist item %d: output exactly the requested number sequence.' % i for i in range(100)
)
SEQUENCE = 'Output only consecutive integers from 1 through 500, separated by commas. Begin with 1,2,3 and continue until the output limit.'


def stream(base, messages, budget):
    payload = {'model': 'DeepSeek-V4-Flash', 'messages': messages, 'temperature': 0,
               'max_tokens': budget, 'stream': True, 'stream_options': {'include_usage': True},
               'chat_template_kwargs': {'thinking': False}}
    request = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(payload, ensure_ascii=False).encode(),
                                    headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    events, pieces, usage = [], [], {}
    done = False
    with urllib.request.urlopen(request, timeout=240) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            value = line[5:].strip()
            if value == b'[DONE]':
                done = True
                break
            packet = json.loads(value)
            if packet.get('error'):
                raise RuntimeError(str(packet['error'])[:220])
            usage = packet.get('usage') or usage
            for choice in packet.get('choices', []):
                content = (choice.get('delta') or {}).get('content')
                if content:
                    pieces.append(content)
                    events.append(time.monotonic())
    end = time.monotonic()
    content = ''.join(pieces)
    count = usage.get('completion_tokens', 0)
    assert done and count and events, ('incomplete stream', count, len(events))
    gaps = [b - a for a, b in zip(events, events[1:])]
    nums = [int(n) for n in re.findall(r'\d+', content)]
    return {'prompt': usage['prompt_tokens'], 'cached': (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
            'generated': count, 'ttft': events[0] - start,
            'decode_tps': (count - 1) / (events[-1] - events[0]) if gaps and events[-1] > events[0] else None,
            'gap_p95': percentile(gaps, .95) if gaps else None, 'max_gap': max(gaps) if gaps else None,
            'elapsed': end - start, 'sequence_ok': len(nums) >= 20 and nums[:-1] == list(range(1, len(nums))),
            'hash': hashlib.sha256(content.encode()).hexdigest()}


def percentile(values, quantile):
    data = sorted(values)
    return data[round((len(data) - 1) * quantile)]


def short(base, number):
    result = stream(base, [{'role': 'system', 'content': SHORT_SYSTEM},
                           {'role': 'user', 'content': 'Queue marker %d. ' % number + SEQUENCE}], 64)
    assert result['sequence_ok'] and result['generated'] == 64, result
    return result


def long(base, round_number, warmup=False):
    nonce = hashlib.sha256(('p800-dynamic-prefill-%d' % round_number).encode()).hexdigest()
    # A nonce early in the first page prevents an accidental cross-round radix hit.
    data = DOCUMENT if warmup else DOCUMENT + '\n' + DOCUMENT[:int(len(DOCUMENT) * .979)]
    result = stream(base, [{'role': 'user', 'content': nonce + '\n' + data + '\n' + SEQUENCE}], 64)
    assert result['sequence_ok'] and result['generated'] == 64 and result['cached'] == 0, result
    if not warmup:
        assert 64000 <= result['prompt'] <= 67500, result
    return result


def wait_idle(base):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        with urllib.request.urlopen(base + '/v1/loads', timeout=5) as response:
            data = json.load(response)['loads']
        if all(not any(row.get(k, 0) for k in ('num_running_reqs', 'num_waiting_reqs',
                                               'num_active_tokens', 'num_waiting_uncached_tokens')) for row in data):
            return
        time.sleep(1)
    raise TimeoutError('server did not become idle')


def mixed_round(base, number):
    wait_idle(base)
    launch = time.monotonic()

    def delayed_short(index):
        target = launch + 0.75 + 1.5 * index
        time.sleep(max(0, target - time.monotonic()))
        result = short(base, 710100 + 100 * number + index)
        assert result['cached'] >= 1024, result
        result['arrival'] = round(target - launch, 3)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=13) as executor:
        long_job = executor.submit(long, base, number)
        short_jobs = [executor.submit(delayed_short, i) for i in range(12)]
        short_results = [job.result() for job in short_jobs]
        long_result = long_job.result()
    return {'long': long_result, 'short': short_results, 'elapsed': time.monotonic() - launch}


def summarize(rounds):
    short_results = [row for burst in rounds for row in burst['short']]
    long_results = [burst['long'] for burst in rounds]
    return {'short_ttft_p50': statistics.median(r['ttft'] for r in short_results),
            'short_ttft_p95': percentile([r['ttft'] for r in short_results], .95),
            'short_decode_tps_p50': statistics.median(r['decode_tps'] for r in short_results),
            'short_gap_p95': percentile([r['gap_p95'] for r in short_results], .95),
            'long_ttft_p50': statistics.median(r['ttft'] for r in long_results),
            'long_decode_tps_p50': statistics.median(r['decode_tps'] for r in long_results),
            'batch_elapsed_p50': statistics.median(b['elapsed'] for b in rounds),
            'short_min_cached': min(r['cached'] for r in short_results),
            'long_input': [r['prompt'] for r in long_results]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--port', type=int, default=18226)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warm-id', type=int, required=True)
    args = parser.parse_args()
    base = 'http://127.0.0.1:%d' % args.port
    with urllib.request.urlopen(base + '/server_info', timeout=10) as response:
        info = json.load(response)
    assert info['max_running_requests'] == 64 and info['context_length'] == 1048576
    assert info['chunked_prefill_size'] == 8192 and info['enable_cache_report']
    wait_idle(base)
    print('preheating', flush=True)
    print('warm short', short(base, 710099), flush=True)
    print('warm long', long(base, args.warm_id, warmup=True), flush=True)
    rounds = []
    for i in range(args.rounds):
        rounds.append(mixed_round(base, i))
        summary = summarize(rounds)
        result = {'summary': summary, 'rounds': rounds}
        temp = ROOT / (args.label + '.tmp')
        temp.write_text(json.dumps(result, indent=2))
        temp.replace(ROOT / (args.label + '.json'))
        print('round', i + 1, summary, flush=True)


if __name__ == '__main__':
    main()
