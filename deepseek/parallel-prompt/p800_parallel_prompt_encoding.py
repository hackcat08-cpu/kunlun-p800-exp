"""Batch the independent text spans between added DeepSeek tokenizer tokens."""

from functools import lru_cache
import json
import logging
import re


LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _splitter(backend):
    config = json.loads(backend.to_str())
    normalizer = config.get('normalizer')
    post_processor = config.get('post_processor')
    if normalizer not in (None, {'type': 'Sequence', 'normalizers': []}):
        return None
    if post_processor is not None and post_processor.get('type') != 'ByteLevel':
        return None
    if config.get('padding') is not None or config.get('truncation') is not None:
        return None
    if config.get('model', {}).get('type') != 'BPE':
        return None
    added = config.get('added_tokens', [])
    if any(v['single_word'] or v['lstrip'] or v['rstrip'] or not v['content'] for v in added):
        return None
    # The model's two added-vocabulary matching passes can differ on overlaps.
    # Only the shipped DeepSeek token syntax and identity normalization qualify.
    ids = {v['content']: v['id'] for v in added}
    if not all(mark in ids for mark in ('<｜User｜>', '<｜Assistant｜>', '｜DSML｜')):
        return None
    if len(ids) != len(added) or not all(text.startswith(('<', '｜')) for text in ids):
        return None
    if any(token[:i] in ids for token in ids for i in range(1, len(token))):
        return None
    return re.compile('|'.join(re.escape(token) for token in ids)), ids


def _batch_encode(backend, spans, markers):
    encoded = backend.encode_batch(spans, add_special_tokens=False)
    result = []
    for part, marker in zip(encoded, markers):
        result.extend(part.ids)
        result.append(marker)
    result.extend(encoded[-1].ids)
    return result


@lru_cache(maxsize=1)
def _report_first_use():
    LOGGER.info('P800 parallel V4.1 prompt encoding active')


def encode_long_prompt(tokenizer, prompt):
    """Use the existing renderer's bytes and return the same model token IDs."""
    if len(prompt) < 32768:
        return tokenizer.encode(prompt)
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        return tokenizer.encode(prompt)
    try:
        splitter = _splitter(backend)
        if splitter is None:
            return tokenizer.encode(prompt)
        pattern, ids = splitter
        start = 0
        spans, marks = [], []
        for match in pattern.finditer(prompt):
            spans.append(prompt[start:match.start()])
            marks.append(ids[match.group()])
            start = match.end()
        spans.append(prompt[start:])
        if sum(len(span) >= 1024 for span in spans) < 3:
            return tokenizer.encode(prompt)
        _report_first_use()
        return _batch_encode(backend, spans, marks)
    except (AttributeError, TypeError, ValueError, RuntimeError) as error:
        LOGGER.debug('Falling back to unsegmented V4.1 encoding: %s', type(error).__name__)
        return tokenizer.encode(prompt)
