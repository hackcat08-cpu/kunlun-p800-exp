"""Replay contiguous P800 decoder stages with resident recurrent and attention state."""
from functools import wraps
from itertools import groupby

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import MoeModelOutputWithPast

from qwen4_xpu_fast import AttentionBuffers, Graph, RecurrentBuffers, short_request


class StageCache:
    def __init__(self, layers, source, bucket, device):
        self.recurrent = {}
        self.attention = {}
        self.length = torch.zeros_like(source.layers[0].cumulative_length_linear, device=device)
        for idx, layer in layers:
            state = source.layers[idx]
            if hasattr(layer, "self_attn"):
                self.attention[idx] = AttentionBuffers(state.keys, state.values, bucket)
            else:
                self.recurrent[idx] = RecurrentBuffers(
                    torch.empty_like(state.conv_states[0]), torch.empty_like(state.recurrent_states[0])
                )

    def seed(self, source):
        for idx, buffers in self.recurrent.items():
            state = source.layers[idx]
            if state.recurrent_states[0] is not buffers.recurrent:
                buffers.conv.copy_(state.conv_states[0])
                buffers.recurrent.copy_(state.recurrent_states[0])
        for idx, buffers in self.attention.items():
            buffers.seed(source.layers[idx])

    def bind(self, source, length):
        self.length.fill_(length)
        for idx, buffers in self.recurrent.items():
            state = source.layers[idx]
            state.conv_states[0] = buffers.conv
            state.recurrent_states[0] = buffers.recurrent
            state.cumulative_length_linear = self.length
        for idx, buffers in self.attention.items():
            state = source.layers[idx]
            state.keys = buffers.keys[..., :length, :]
            state.values = buffers.values[..., :length, :]

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.recurrent[layer_idx].conv

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.recurrent[layer_idx].recurrent

    def is_recording_past(self, layer_idx):
        return False

    def increase_count(self, layer_idx, state_idx=0):
        pass

    def update_recurrent_state(self, state, layer_idx, state_idx=0):
        return self.recurrent[layer_idx].recurrent.copy_(state)

    def attention_buffers(self, layer_idx):
        buffers = self.attention[layer_idx]
        buffers.index = self.index
        return buffers


class DecoderStage:
    def __init__(self, layers, device):
        self.layers = layers
        self.device = device
        self.has_attention = any(hasattr(layer, "self_attn") for _, layer in layers)
        self.graphs = {}

    def apply(self, hidden, pos, cache, position):
        torch.cuda.set_device(self.device)
        hidden = hidden.to(self.device)
        cos, sin = (value.to(self.device) for value in pos)
        slot = torch.full((1,), position, device=self.device, dtype=torch.long)
        inputs = (hidden, cos, sin, slot)
        bucket = max(128, 1 << position.bit_length()) if self.has_attention else 0
        if bucket not in self.graphs:
            buffers = StageCache(self.layers, cache, bucket, self.device)
            buffers.seed(cache)

            def run(states, cos, sin, index):
                buffers.index = index
                for _, layer in self.layers:
                    states = layer(states, position_embeddings=(cos, sin), cache=buffers)
                return states

            self.graphs[bucket] = (Graph(run, inputs), buffers)
        graph, buffers = self.graphs[bucket]
        buffers.seed(cache)
        result = graph(*inputs)
        buffers.bind(cache, position + 1)
        return result


def install_stages(model):
    text = model.model.language_model
    original = text.forward
    stages = []
    for (device, eager), group in groupby(
        enumerate(text.layers), lambda entry: (next(entry[1].parameters()).device, entry[1].ple is not None)
    ):
        layers = list(group)
        stages.append((device, layers[0][1] if eager else DecoderStage(layers, device), eager))
    attention_idx = next(i for i, layer in enumerate(text.layers) if hasattr(layer, "self_attn"))
    primary = text.embed_tokens.weight.device

    @wraps(original)
    def forward(input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, ple_input_ids=None, **kwargs):
        if (
            not short_request.get() or inputs_embeds is None or inputs_embeds.shape[:2] != (1, 1)
            or not isinstance(cache, DynamicCache) or not cache.layers[attention_idx].is_initialized
            or kwargs.get("cu_seq_lens_q") is not None or ple_input_ids is None
        ):
            return original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                            inputs_embeds=inputs_embeds, use_cache=use_cache, ple_input_ids=ple_input_ids, **kwargs)

        position = cache.layers[attention_idx].get_seq_length()
        if position_ids is None:
            position_ids = torch.full((3, 1, 1), position, dtype=torch.long, device=primary)
        elif position_ids.ndim == 2 or position_ids.shape[0] == 1:
            position_ids = position_ids.reshape(1, 1, 1).expand(3, 1, 1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[1:]
        pos = text.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds.repeat(1, 1, text.config.hc_count)
        for device, stage, eager in stages:
            if eager:
                torch.cuda.set_device(device)
                hidden = stage(hidden, position_embeddings=pos, cache=cache, ple_input_ids=ple_input_ids)
            else:
                hidden = stage.apply(hidden, pos, cache, position)
        torch.cuda.set_device(primary)
        hidden = text.hyper_connection_mixer(hidden.to(primary))
        return MoeModelOutputWithPast(last_hidden_state=hidden, cache=cache)

    text.forward = forward
