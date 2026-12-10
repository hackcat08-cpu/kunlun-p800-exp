"""Graph replay for Qwen4 trial tokens, retaining enough state to roll back rejected tokens."""
import os
from contextvars import ContextVar
from itertools import groupby

import kunlun_ops
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

from qwen4_int8_linear import Int8Projection
from qwen4_xpu_fast import Graph
from qwen4_xpu_stages import StageCache

trace = ContextVar("qwen4_verify_cache", default=None)


def install_trace():
    original = qwen4.torch_chunk_gated_delta_rule

    def traced_chunk(query, key, value, g, beta, initial_state=None, output_final_state=False,
                     use_qk_l2norm_in_kernel=False, **kwargs):
        recorder = trace.get()
        if recorder is None:
            return original(query, key, value, g=g, beta=beta, initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        group = value.shape[2] // key.shape[2]
        q = query.repeat_interleave(group, dim=2).contiguous()
        k = key.repeat_interleave(group, dim=2).contiguous()
        result, states = kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2(
            q, k, value.contiguous(), g.contiguous(), beta.contiguous(),
            q.shape[-1] ** -0.5, initial_state.transpose(-1, -2).contiguous(),
            inplace_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_h0_transposed=True,
        )
        recorder.recurrent_trail[recorder.current] = states
        return result, states[-1:].transpose(-1, -2).contiguous()

    qwen4.torch_chunk_gated_delta_rule = traced_chunk


class VerifyCache(StageCache):
    def __init__(self, layers, cache, bucket, device):
        super().__init__(layers, cache, bucket, device)
        self.conv_trail = {}
        self.recurrent_trail = {}

    def get_recurrent_states_to_keep(self, layer_idx):
        return 0

    def update_conv_state(self, value, layer_idx, state_idx=0, conv_kernel_size=None):
        conv = self.recurrent[layer_idx].conv
        combined = torch.cat((conv, value), dim=-1)
        self.conv_trail[layer_idx] = combined
        conv.copy_(combined[..., -conv.shape[-1]:])
        return combined

    def restore_batch(self, count):
        for idx, buffers in self.recurrent.items():
            new_state = self.recurrent_trail[idx][count - 1:count].transpose(-1, -2)
            buffers.recurrent.copy_(new_state)
            buffers.conv.copy_(self.conv_trail[idx][..., count:count + buffers.conv.shape[-1]])


class VerifyStage:
    def __init__(self, layers, device):
        self.layers = layers
        self.device = device
        self.has_attention = any(hasattr(layer, "self_attn") for _, layer in layers)
        self.graphs = {}

    def run(self, hidden, pos, source, offset):
        torch.cuda.set_device(self.device)
        width = hidden.shape[1]
        bucket = max(128, 1 << (offset + width - 1).bit_length()) if self.has_attention else 0
        key = bucket, width
        slots = torch.arange(offset, offset + width, device=self.device)
        inputs = (hidden.to(self.device), pos[0].to(self.device), pos[1].to(self.device), slots)
        if key not in self.graphs:
            state = VerifyCache(self.layers, source, bucket, self.device)
            state.seed(source)

            def body(states, cos, sin, index):
                flag = trace.set(state)
                state.index = index
                try:
                    for idx, layer in self.layers:
                        state.current = idx
                        states = layer(states, position_embeddings=(cos, sin), cache=state)
                finally:
                    trace.reset(flag)
                return states

            self.graphs[key] = (Graph(body, inputs), state)
        graph, state = self.graphs[key]
        state.seed(source)
        return graph(*inputs), state


class Verifier:
    def __init__(self, model):
        self.model = model
        self.text = model.model.language_model
        self.primary = self.text.embed_tokens.weight.device
        if os.environ.get("QWEN4_INT8_VERIFY") == "1":
            self.logits = Int8Projection(model.lm_head.weight)
        else:
            self.logits = model.lm_head
        self.stages = []
        for (device, ple), items in groupby(
                enumerate(self.text.layers),
                lambda entry: (next(entry[1].parameters()).device, entry[1].ple is not None)):
            layers = list(items)
            self.stages.append((device, layers[0] if ple else VerifyStage(layers, device), ple))

    def run(self, ids, source, offset):
        torch.cuda.set_device(self.primary)
        width = ids.shape[1]
        embedded = self.text.embed_tokens(ids)
        pos_ids = torch.arange(offset, offset + width, device=self.primary).view(1, 1, width).expand(3, 1, width)
        positions = self.text.rotary_emb(embedded, pos_ids)
        hidden = embedded.repeat(1, 1, self.text.config.hc_count)
        states = []
        ple_state = None
        for device, stage, ple in self.stages:
            if ple:
                idx, layer = stage
                torch.cuda.set_device(device)
                ple_state = source.layers[idx]
                ple_state.activate_past_recording(recurrent_states_to_keep=width - 1)
                hidden = layer(hidden, position_embeddings=positions, cache=source, ple_input_ids=ids)
            else:
                hidden, state = stage.run(hidden, positions, source, offset)
                states.append((device, state))
        torch.cuda.set_device(self.primary)
        sample = self.text.hyper_connection_mixer(hidden.to(self.primary))
        next_ids = self.logits(sample).argmax(dim=-1)
        return next_ids, hidden, (states, ple_state)

    def commit(self, cache, trial, offset, width, accepted):
        states, ple_state = trial
        for device, state in states:
            torch.cuda.set_device(device)
            if accepted < width:
                state.restore_batch(accepted)
            state.bind(cache, offset + accepted)
        torch.cuda.set_device(self.primary)
        if ple_state is not None:
            ple_state.crop(accepted - width)
            ple_state.record_past = False
