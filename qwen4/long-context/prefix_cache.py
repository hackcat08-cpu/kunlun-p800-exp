"""Exact-token, block-aligned prefill cache for the single-sequence TP worker."""
from dataclasses import dataclass, field
from itertools import takewhile

from transformers.cache_utils import StaticCache

PREFILL_CHUNK = 192
CHECKPOINT_STRIDE = 4 * PREFILL_CHUNK
MIN_PROMPT = 3072
MAX_PROMPT = 131072
MAX_CAPACITY = 262144


def cache_capacity(required):
    return max(32768, 1 << (required - 1).bit_length())


def capture(cache):
    snapshot = []
    for layer in cache.layers:
        if hasattr(layer, "compressed_states"):
            snapshot.append({name: tail.clone() for name, tail in layer.compression_tails.items()})
        else:
            snapshot.append((
                {idx: tensor.clone() for idx, tensor in layer.conv_states.items() if tensor is not None},
                {idx: tensor.clone() for idx, tensor in layer.recurrent_states.items() if tensor is not None},
                layer.cumulative_length_linear.clone(),
                layer.has_previous_state.copy(),
            ))
    return snapshot


def restore(cache, position, snapshot):
    for layer, saved in zip(cache.layers, snapshot):
        if hasattr(layer, "compressed_states"):
            # A full group boundary leaves all earlier keys and compressed groups intact.
            layer.cumulative_length.fill_(position)
            for name, tail in saved.items():
                layer.compression_tails[name].copy_(tail)
        else:
            conv, recurrent, length, has_previous = saved
            for sources, targets in ((conv, layer.conv_states), (recurrent, layer.recurrent_states)):
                for idx, source in sources.items():
                    targets[idx].copy_(source)
            layer.cumulative_length_linear.copy_(length)
            layer.has_previous_state.update(has_previous)


@dataclass(eq=False)
class Prefix:
    cache: StaticCache
    capacity: int
    tokens: tuple
    checkpoints: dict = field(default_factory=dict)

    def rollback(self, position):
        restore(self.cache, position, self.checkpoints[position])
        self.checkpoints = {end: state for end, state in self.checkpoints.items() if end <= position}

    def grow(self, capacity):
        if capacity <= self.capacity:
            return
        for layer in self.cache.layers:
            if not hasattr(layer, "compressed_states"):
                continue
            layer.max_cache_len = capacity
            for name in ("keys", "values"):
                src = getattr(layer, name)
                shape = (*src.shape[:-2], capacity, src.shape[-1])
                dest = src.new_zeros(shape)
                dest[..., :self.capacity, :].copy_(src)
                setattr(layer, name, dest)
            for name, src in layer.compressed_states.items():
                dest = src.new_zeros((*src.shape[:-2], capacity // 4, src.shape[-1]))
                dest[..., :src.shape[-2], :].copy_(src)
                layer.compressed_states[name] = dest
        self.capacity = capacity

    def record(self, position):
        self.checkpoints[position] = capture(self.cache)
        older_than = position - 16 * CHECKPOINT_STRIDE
        sparse_stride = 4 * CHECKPOINT_STRIDE
        prune_at = older_than - older_than % CHECKPOINT_STRIDE
        if prune_at % sparse_stride:
            self.checkpoints.pop(prune_at, None)


class PrefixCache:
    def __init__(self, config, entries=3):
        self.config = config
        self.entries = entries
        self.recent = []

    def take(self, ids, capacity, max_reuse):
        size = ids.shape[-1]
        if self.entries <= 0 or not MIN_PROMPT <= size <= MAX_PROMPT or capacity > MAX_CAPACITY:
            return None, 0
        tokens = tuple(ids[0].tolist())
        position, match = 0, None
        for entry in reversed(self.recent):
            overlap = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(tokens, entry.tokens)))
            usable = max((end for end in entry.checkpoints if end <= min(overlap, max_reuse)), default=0)
            if usable > position:
                position, match = usable, entry
        if match is None:
            # Bin capacity to allow subsequent turns and different completion limits.
            capacity = cache_capacity(capacity)
            match = Prefix(StaticCache(config=self.config, max_cache_len=capacity), capacity, tokens)
        else:
            # Drop the entry while mutating it so an exception cannot make it reusable.
            self.recent.remove(match)
            match.rollback(position)
            match.grow(cache_capacity(capacity))
            match.tokens = tokens
        return match, position

    def publish(self, entry):
        if entry.checkpoints:
            self.recent.append(entry)
            del self.recent[:-self.entries]
