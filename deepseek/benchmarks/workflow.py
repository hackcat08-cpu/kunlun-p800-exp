import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request

import mixed_bench as mix


ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:18226'
DOCUMENT = mix.DOCUMENT
CODE = 'P800-7149'
TOOL = {'type': 'function', 'function': {'name': 'read_audit_marker', 'description': 'Read the requested audit marker.',
        'parameters': {'type': 'object', 'properties': {'section': {'type': 'string'}}, 'required': ['section']}}}
NAMED = {'type': 'function', 'function': {'name': 'read_audit_marker'}}


def ask(messages, limit, stream=False, choice='none'):
    options = {'model': 'DeepSeek-V4-Flash', 'temperature': 0, 'max_tokens': limit,
               'chat_template_kwargs': {'thinking': False}, 'messages': messages, 'tools': [TOOL],
               'tool_choice': choice, 'stream': stream}
    if stream:
        options['stream_options'] = {'include_usage': True}
    request = urllib.request.Request(BASE + '/v1/chat/completions', data=json.dumps(options, ensure_ascii=False).encode(),
                                     headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=240) as response:
        if not stream:
            result = json.load(response)
            return result['choices'][0]['message'], usage_metrics(result['usage'], time.monotonic() - start)
        chunks, times, usage, done = [], [], None, False
        for line in response:
            if not line.startswith(b'data:'):
                continue
            payload = line[5:].strip()
            if payload == b'[DONE]':
                done = True
                break
            value = json.loads(payload)
            if value.get('error'):
                raise RuntimeError(str(value['error'])[:250])
            usage = value.get('usage') or usage
            for candidate in value.get('choices', []):
                text = (candidate.get('delta') or {}).get('content')
                if text:
                    chunks.append(text)
                    times.append(time.monotonic())
    assert done and times and usage, ('incomplete stream', done, len(times))
    result = usage_metrics(usage, time.monotonic() - start)
    result['ttft'] = times[0] - start
    result['decode_tps'] = (result['output'] - 1) / (times[-1] - times[0]) if len(times) > 1 else None
    text = ''.join(chunks).strip()
    result['hash'] = hashlib.sha256(text.encode()).hexdigest()
    return text, result


def usage_metrics(usage, elapsed):
    return {'prompt': usage['prompt_tokens'], 'output': usage['completion_tokens'],
            'cached': (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0), 'elapsed': elapsed}


def history(number, cold=True):
    marker = hashlib.sha256(('harness-512-ab-v3-%s' % number).encode()).hexdigest()
    text = DOCUMENT + '\n' + DOCUMENT[:int(len(DOCUMENT) * .95)] if cold else DOCUMENT
    width = (len(text) + 11) // 12
    messages = [{'role': 'system', 'content': marker + '\nFollow the final user instruction for each audit round.'}]
    for i, start in enumerate(range(0, len(text), width)):
        call = 'history_%02d' % i
        messages.extend([{'role': 'user', 'content': 'Read audit section %02d.' % i},
                         {'role': 'assistant', 'tool_calls': [{'id': call, 'type': 'function', 'function': {
                             'name': 'read_audit_marker', 'arguments': json.dumps({'section': '%02d' % i})}}]},
                         {'role': 'tool', 'tool_call_id': call, 'content': text[start:start + width]},
                         {'role': 'assistant', 'content': 'Section recorded.'}])
    return messages


def assert_sequence(text, at_least):
    digits = [int(x) for x in re.findall(r'\d+', text)]
    assert len(digits) >= at_least and digits[:-1] == list(range(1, len(digits))), (len(digits), text[:130], digits[-8:])


def workflow(number):
    messages = history(number)
    long_instruction = ('Print only consecutive positive integers starting from 1, with a comma between each. '
                        'Continue through at least 1000 without a preface, explanation, or line breaks.')
    messages.append({'role': 'user', 'content': long_instruction})
    start = time.monotonic()
    text, cold = ask(messages, 512, stream=True)
    assert cold['cached'] == 0 and 64000 <= cold['prompt'] <= 68000 and cold['output'] == 512, cold
    assert_sequence(text, 150)
    messages.extend([{'role': 'assistant', 'content': text},
                     {'role': 'user', 'content': 'Now call read_audit_marker with section set to last.'}])
    action, call = ask(messages, 96, choice=NAMED)
    tool_calls = action.get('tool_calls') or []
    assert len(tool_calls) == 1 and tool_calls[0]['function']['name'] == 'read_audit_marker', action
    args = json.loads(tool_calls[0]['function']['arguments'])
    assert args == {'section': 'last'}, args
    messages.extend([{'role': 'assistant', 'content': action.get('content') or '', 'tool_calls': tool_calls},
                     {'role': 'tool', 'tool_call_id': tool_calls[0]['id'], 'content': 'The final marker is ' + CODE + '.'},
                     {'role': 'user', 'content': 'Output only the exact marker from the tool on the first line. '
                      'On the next line print consecutive integers starting with 1, separated only by commas, '
                      'and continue through 1000.'}])
    final, output = ask(messages, 256, stream=True)
    line, _, sequence = final.partition('\n')
    assert re.search(r'(?<![\w-])' + re.escape(CODE) + r'(?![\w-])', line) and output['output'] == 256, (final[:150], output)
    assert_sequence(sequence, 70)
    assert call['cached'] >= 62000 and output['cached'] >= 62000, (call, output)
    return {'cold_512': cold, 'tool': call, 'final_256': output, 'elapsed': time.monotonic() - start}


def mixed(number):
    mix.wait_idle(BASE)
    start = time.monotonic()

    def hot(index):
        arrival = start + 0.75 + index * 1.5
        time.sleep(max(0, arrival - time.monotonic()))
        value = mix.short(BASE, 910000 + 100 * number + index)
        assert value['cached'] == 1280, value
        return value

    with ThreadPoolExecutor(max_workers=9) as runner:
        long = runner.submit(workflow, number)
        short = [runner.submit(hot, i) for i in range(8)]
        hot_results = [future.result() for future in short]
        long_result = long.result()
    return {'long': long_result, 'hot': hot_results, 'elapsed': time.monotonic() - start}


def summary(rounds):
    hot = [v for r in rounds for v in r['hot']]
    long = [r['long'] for r in rounds]
    return {'workflow_p50': statistics.median(x['elapsed'] for x in long),
            'batch_p50': statistics.median(x['elapsed'] for x in rounds),
            'cold_ttft_p50': statistics.median(x['cold_512']['ttft'] for x in long),
            'cold_decode_p50': statistics.median(x['cold_512']['decode_tps'] for x in long),
            'cold_elapsed_p50': statistics.median(x['cold_512']['elapsed'] for x in long),
            'tool_elapsed_p50': statistics.median(x['tool']['elapsed'] for x in long),
            'final_elapsed_p50': statistics.median(x['final_256']['elapsed'] for x in long),
            'final_decode_p50': statistics.median(x['final_256']['decode_tps'] for x in long),
            'hot_ttft_p50': statistics.median(x['ttft'] for x in hot),
            'hot_ttft_p95': mix.percentile([x['ttft'] for x in hot], .95),
            'hot_decode_p50': statistics.median(x['decode_tps'] for x in hot),
            'hot_elapsed_p95': mix.percentile([x['elapsed'] for x in hot], .95),
            'cold_tokens': [x['cold_512']['prompt'] for x in long],
            'final_min_cache': min(x['final_256']['cached'] for x in long)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    with urllib.request.urlopen(BASE + '/server_info', timeout=12) as response:
        config = json.load(response)
    assert config['max_running_requests'] == 64 and config['context_length'] == 1048576
    assert config['cuda_graph_max_bs_decode'] == 8 and not config['disable_overlap_schedule']
    assert config['schedule_policy'] == ('fcfs' if args.label == 'fixed' else 'shortest-prefill-first')
    mix.wait_idle(BASE)
    print('warm_short', mix.short(BASE, 909999), flush=True)
    warm = history(96, cold=False)
    warm.append({'role': 'user', 'content': 'Output the numbers from 1 through 1000, separated by commas.'})
    text, status = ask(warm, 64, stream=True)
    assert_sequence(text, 20)
    print('warm_32k', status, flush=True)
    rounds = []
    for number in range(args.rounds):
        rounds.append(mixed(number))
        totals = summary(rounds)
        tmp = ROOT / (args.label + '.tmp')
        tmp.write_text(json.dumps({'rounds': rounds, 'summary': totals}, indent=2))
        tmp.replace(ROOT / (args.label + '.json'))
        print('round', number + 1, json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
