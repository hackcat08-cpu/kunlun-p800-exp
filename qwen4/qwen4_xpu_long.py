"""Bounded prefill and indexed attention for long, unpadded Qwen4 text requests."""
from contextvars import ContextVar
from time import perf_counter

import torch
from transformers.cache_utils import StaticCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

request_end = ContextVar("qwen4_long_current_position", default=None)


def sparse_indices(indexer, hidden_states, position_embeddings, mask, cache, position):
    batch, tokens, _ = hidden_states.shape
    shape = (batch, tokens, -1, indexer.index_head_dim)
    group = indexer.compress_ratio
    tail = cache.get_compression_tail(indexer.layer_idx)
    cos, sin = position_embeddings
    qk = indexer.index_qk_proj(hidden_states)
    query, key = torch.split(qk, [
        indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim
    ], dim=-1)
    query = indexer.q_layernorm(query.reshape(shape))
    query = qwen4.apply_rotary_pos_emb(query, cos=cos, sin=sin, unsqueeze_dim=2)
    key = key.reshape(shape).squeeze(2)
    rope_dim = cos.shape[-1]
    candidates = torch.cat((key, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
    groups, tail = qwen4.prepare_compression_groups(candidates, mask, group_size=group, tail=tail)
    keys, cos_groups, sin_groups = groups.split([indexer.index_head_dim, rope_dim, rope_dim], dim=-1)
    pooled = indexer.k_layernorm(keys.float().mean(dim=2).to(key.dtype))
    pooled = qwen4.apply_rotary_pos_emb(pooled.unsqueeze(2), cos=cos_groups[:, :, 0],
                                      sin=sin_groups[:, :, 0], unsqueeze_dim=2).squeeze(2)
    keys = cache.update_compressed_states(
        pooled, indexer.layer_idx, mask, tokens, group_size=group, tail=tail, groups=groups
    )
    # The unused tail of a static cache cannot affect the indexer.
    keys = keys[:, :(position + group - 1) // group]
    scores = torch.matmul(query.float(), keys.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / (indexer.index_head_dim ** 0.5)
    return qwen4.select_compression_indices(scores, mask, indexer.token_budget, group_size=group)


def gathered_attention(layer, query, key, value, indices):
    batch, heads, tokens, dimension = query.shape
    kv_heads = key.shape[1]
    raw = indices.to(torch.long)
    selected = raw.clamp(0, key.shape[-2] - 1)
    batches = torch.arange(batch, device=key.device).view(batch, 1, 1)
    keys = key.transpose(1, 2)[batches, selected].transpose(2, 3)
    values = value.transpose(1, 2)[batches, selected].transpose(2, 3)
    grouped = query.transpose(1, 2).reshape(batch, tokens, kv_heads, heads // kv_heads, dimension)
    scores = torch.matmul(grouped, keys.transpose(-1, -2)) * layer.scaling
    scores = scores.masked_fill((raw < 0)[:, :, None, None, :], float("-inf"))
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probabilities, values).reshape(batch, tokens, heads * dimension)


def install():
    previous = qwen4.Qwen4MoeTextAttention.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        end = request_end.get()
        if end is None:
            return previous(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)

        batch, tokens, _ = hidden_states.shape
        shape = (batch, tokens, -1, self.head_dim)
        query, gate = self.q_proj(hidden_states).view(batch, tokens, -1, 2 * self.head_dim).chunk(2, dim=-1)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        query, key = qwen4.apply_rotary_pos_emb(query, key, *position_embeddings)
        key, value = cache.update(key, value, self.layer_idx, kwargs=kwargs)
        indices = sparse_indices(self.indexer, hidden_states, position_embeddings, attention_mask, cache, end)
        output = gathered_attention(self, query, key, value, indices)
        return self.o_proj(output * gate.reshape(batch, tokens, -1).sigmoid()), None

    qwen4.Qwen4MoeTextAttention.forward = forward


def generate(model, input_ids, max_new_tokens, temperature, chunk_size=192, reserve_context=None):
    required = input_ids.shape[1] + max_new_tokens
    capacity = max(required, reserve_context or required)
    started = perf_counter()
    device = input_ids.device
    config = model.config.text_config
    prompt = input_ids.shape[1]
    cache = StaticCache(config=config, max_cache_len=capacity)
    positions = torch.arange(-capacity, 1, device=device, dtype=torch.long)
    eos = model.generation_config.eos_token_id
    end_ids = {eos} if isinstance(eos, int) else set(eos or [])

    def run(tokens, start):
        end = start + tokens.shape[1]
        pos = torch.arange(start, end, device=device).view(1, 1, -1).expand(3, 1, -1)
        mask = {"indexed_attention": (positions + end).unsqueeze(0), "linear_attention": None}
        flag = request_end.set(end)
        try:
            output = model(input_ids=tokens, attention_mask=mask, position_ids=pos,
                           use_cache=True, cache=cache, logits_to_keep=1, return_dict=True)
        finally:
            request_end.reset(flag)
        return output.logits[:, -1]

    for start in range(0, prompt, chunk_size):
        scores = run(input_ids[:, start:start + chunk_size], start)

    torch.cuda.synchronize(device)
    prefill_s = perf_counter() - started
    emitted = []
    for index in range(max_new_tokens):
        if temperature:
            token = torch.multinomial(torch.softmax(scores.float() / temperature, dim=-1), num_samples=1)
        else:
            token = scores.argmax(dim=-1, keepdim=True)
        value = token.item()
        emitted.append(value)
        if value in end_ids or index + 1 == max_new_tokens:
            break
        scores = run(token, prompt + index)
    return emitted, {"prefill_s": round(prefill_s, 3)}
