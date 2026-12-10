"""Short-context attention and replayable decode kernels for the Qwen4 P800 service."""
from contextvars import ContextVar
from functools import wraps

import torch
from transformers.cache_utils import DynamicCompressedLayer
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

short_request = ContextVar("qwen4_short_request", default=False)
attention_forward = qwen4.Qwen4MoeTextAttention.forward


def short_attention(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    if not short_request.get():
        return attention_forward(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)

    batch, tokens, _ = hidden_states.shape
    shape = (batch, tokens, -1, self.head_dim)
    query, gate = self.q_proj(hidden_states).view(batch, tokens, -1, 2 * self.head_dim).chunk(2, dim=-1)
    query = self.q_norm(query).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    query, key = qwen4.apply_rotary_pos_emb(query, key, *position_embeddings)
    if hasattr(cache, "attention_buffers"):
        cache = cache.attention_buffers(self.layer_idx)
    if cache is not None:
        key, value = cache.update(key, value, self.layer_idx, kwargs=kwargs)

    causal_mask = cache.mask if isinstance(cache, AttentionBuffers) else None
    if tokens > 1 and not isinstance(cache, AttentionBuffers):
        past = key.shape[-2] - tokens
        causal_mask = query.new_full((tokens, key.shape[-2]), float("-inf")).triu_(past + 1)
    output, weights = qwen4.eager_attention_forward(
        self, query, key, value, causal_mask, scaling=self.scaling,
    )
    output = output.reshape(batch, tokens, -1)
    return self.o_proj(output * gate.reshape(batch, tokens, -1).sigmoid()), weights


class Graph:
    def __init__(self, run, inputs):
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        self.copy_inputs(inputs)
        device = inputs[0].device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run(*self.inputs)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = run(*self.inputs)

    def copy_inputs(self, inputs):
        for static, current in zip(self.inputs, inputs):
            static.copy_(current)

    def __call__(self, *inputs):
        self.copy_inputs(inputs)
        self.graph.replay()
        return self.output


class RecurrentBuffers:
    def __init__(self, conv, recurrent):
        self.conv = conv
        self.recurrent = recurrent

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.recurrent

    def is_recording_past(self, layer_idx):
        return False

    def increase_count(self, layer_idx, state_idx=0):
        pass

    def update_recurrent_state(self, state, layer_idx, state_idx=0):
        return self.recurrent.copy_(state)


def graph_recurrent_layer(layer):
    original = layer.forward
    layer_idx = layer.linear_attn.layer_idx
    graphs = {}

    @wraps(original)
    def wrapped(hidden_states, position_embeddings, attention_mask=None, conv_mask=None,
                cache=None, ple_input_ids=None, **kwargs):
        if (
            hidden_states.shape[:2] != (1, 1) or cache is None
            or cache.is_recording_past(layer_idx) or kwargs.get("cu_seq_lens_q") is not None
        ):
            return original(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, **kwargs)
        conv = cache.get_conv_state(layer_idx)
        recurrent = cache.get_recurrent_state(layer_idx)
        if conv is None or recurrent is None:
            return original(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, **kwargs)

        masked = conv_mask is not None
        values = (hidden_states, conv, recurrent, conv_mask) if masked else (hidden_states, conv, recurrent)
        if masked not in graphs:
            def run(hidden, conv_state, recurrent_state, mask=None):
                buffers = RecurrentBuffers(conv_state, recurrent_state)
                return original(hidden, None, conv_mask=mask, cache=buffers)
            graphs[masked] = Graph(run, values)
        graph = graphs[masked]
        output = graph(*values)
        conv.copy_(graph.inputs[1])
        cache.increase_count(layer_idx, 0)
        cache.update_recurrent_state(graph.inputs[2], layer_idx)
        return output

    layer.forward = wrapped


class AttentionBuffers:
    def __init__(self, keys, values, length):
        key_shape = (*keys.shape[:-2], length, keys.shape[-1])
        value_shape = (*values.shape[:-2], length, values.shape[-1])
        self.keys = keys.new_zeros(key_shape)
        self.values = values.new_zeros(value_shape)
        self.slots = torch.arange(length, device=keys.device)

    @property
    def mask(self):
        return self.keys.new_zeros((self.index.numel(), self.slots.numel())).masked_fill(
            self.slots.unsqueeze(0) > self.index.unsqueeze(-1), float("-inf")
        )

    def update(self, key, value, layer_idx, kwargs=None):
        self.keys.index_copy_(-2, self.index, key)
        self.values.index_copy_(-2, self.index, value)
        return self.keys, self.values

    def seed(self, layer):
        if self.keys.data_ptr() != layer.keys.data_ptr():
            count = layer.keys.shape[-2]
            self.keys[..., :count, :].copy_(layer.keys)
            self.values[..., :count, :].copy_(layer.values)


def graph_attention_layer(layer):
    original = layer.forward
    layer_idx = layer.self_attn.layer_idx
    graphs = {}

    @wraps(original)
    def wrapped(hidden_states, position_embeddings, attention_mask=None, conv_mask=None,
                cache=None, ple_input_ids=None, **kwargs):
        fallback = (
            not short_request.get() or hidden_states.shape[:2] != (1, 1) or cache is None
            or conv_mask is not None or kwargs.get("cu_seq_lens_q") is not None
        )
        if fallback:
            return original(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, **kwargs)

        cache_layer = cache.layers[layer_idx]
        if not isinstance(cache_layer, DynamicCompressedLayer) or cache_layer.record_past or not cache_layer.is_initialized:
            return original(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, **kwargs)

        tokens = cache_layer.get_seq_length()
        bucket = max(128, 1 << tokens.bit_length())
        index = torch.full((1,), tokens, dtype=torch.long, device=hidden_states.device)
        args = (hidden_states, *position_embeddings, index)
        if bucket not in graphs:
            buffers = AttentionBuffers(cache_layer.keys, cache_layer.values, bucket)
            buffers.seed(cache_layer)

            def run(hidden, cos, sin, slot):
                buffers.index = slot
                return original(hidden, (cos, sin), cache=buffers)

            graphs[bucket] = (Graph(run, args), buffers)
        graph, buffers = graphs[bucket]
        buffers.seed(cache_layer)
        output = graph(*args)
        cache_layer.keys = buffers.keys[..., :tokens + 1, :]
        cache_layer.values = buffers.values[..., :tokens + 1, :]
        return output

    layer.forward = wrapped


def graph_stateless(module):
    original = module.forward
    graph = None

    @wraps(original)
    def wrapped(hidden_states):
        nonlocal graph
        if hidden_states.shape[:2] != (1, 1):
            return original(hidden_states)
        if graph is None:
            graph = Graph(original, (hidden_states,))
        return graph(hidden_states)

    module.forward = wrapped


def install(model, use_graphs, graph_attention=False):
    qwen4.Qwen4MoeTextAttention.forward = short_attention
    if not use_graphs:
        return
    for layer in model.model.language_model.layers:
        if hasattr(layer, "linear_attn") and layer.ple is None:
            graph_recurrent_layer(layer)
        elif graph_attention and hasattr(layer, "self_attn"):
            graph_attention_layer(layer)
        else:
            graph_stateless(layer.attn_hyper_connection)
            graph_stateless(layer.mlp_hyper_connection)
            graph_stateless(layer.mlp)
