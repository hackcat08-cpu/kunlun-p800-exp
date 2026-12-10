"""Latency-budgeted prefill for the P800 TP8 scheduler.

All inputs are scheduler metadata shared by the tensor-parallel ranks. A local
clock or elapsed-time estimate from a single rank must never choose a batch.
"""

import math


MIN_LONG_INPUT = 16_384
FIRST_CHUNK_SECONDS = 3.3
COMPETING_CHUNK_SECONDS = 2.75
SOLO_CHUNK_SECONDS = 7.6
DECODE_STEPS = 10


def choose_budget(ceiling, page_size, continuation, waiting, running):
    """Return (token ceiling, modeled prefix, time budget), or no override."""
    if not ceiling:
        return None
    if continuation is not None:
        if len(continuation.origin_input_ids) < MIN_LONG_INPUT:
            return None
        prefix = len(continuation.prefix_indices)
        competing = bool(waiting) or not running.is_empty()
        seconds = COMPETING_CHUNK_SECONDS if competing else SOLO_CHUNK_SECONDS
    else:
        long_requests = (req for req in waiting if len(req.origin_input_ids) >= MIN_LONG_INPUT)
        request = next(long_requests, None)
        if request is None:
            return None
        prefix = request.num_matched_prefix_tokens
        seconds = FIRST_CHUNK_SECONDS
        if len(waiting) > 1 or not running.is_empty():
            seconds = COMPETING_CHUNK_SECONDS

    # T(q, c) = startup + q * (linear + prefix_cost * c) + quadratic * q².
    # Calibrated for 8K Kunlun chunks at about 6.5s, with a guarded prefix
    # term for compressed attention. Keep the result aligned to 128 tokens.
    startup = .15
    linear = .00074 + 2.1e-9 * prefix
    quadratic = 4e-9
    remaining = seconds - startup
    root = 2 * remaining / (linear + math.sqrt(linear * linear + 4 * quadratic * remaining))
    alignment = 128 * page_size // math.gcd(128, page_size)
    minimum = min(ceiling, max(1024, alignment))
    tokens = max(minimum, min(ceiling, int(root) // alignment * alignment))
    return tokens, prefix, seconds
