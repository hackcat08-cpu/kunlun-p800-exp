"""Single-device Kunlun kernels for Qwen4 text inference."""
import os

import torch
import torch.nn.functional as F
import kunlun_ops
import xspeedgate_ops  # Registers the Kunlun MoE packing operator.
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

REFERENCE_RECURRENT = qwen4.torch_recurrent_gated_delta_rule
REFERENCE_CHUNK = qwen4.torch_chunk_gated_delta_rule
REFERENCE_EXPERTS = qwen4.Qwen4MoeTextExperts.forward
MAX_GDN_TOKENS = 128


def recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, *, cu_seqlens=None, **kwargs):
    if query.device.type != "cuda" or query.dtype != torch.bfloat16 or query.shape[0] != 1 or cu_seqlens is not None:
        return REFERENCE_RECURRENT(
            query, key, value, g, beta, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens, **kwargs,
        )
    group_size = value.shape[2] // key.shape[2]
    query = query.repeat_interleave(group_size, dim=2).contiguous()
    key = key.repeat_interleave(group_size, dim=2).contiguous()
    k_dim, v_dim = key.shape[-1], value.shape[-1]
    if initial_state is None:
        state = torch.zeros((1, value.shape[2], v_dim, k_dim), device=value.device, dtype=torch.float32)
    else:
        state = initial_state.transpose(-1, -2).contiguous()

    outputs = []
    for start in range(0, query.shape[1], MAX_GDN_TOKENS):
        part = slice(start, start + MAX_GDN_TOKENS)
        result, native_states = kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2(
            query[:, part].contiguous(), key[:, part].contiguous(),
            value[:, part].contiguous(), g[:, part].contiguous(), beta[:, part].contiguous(),
            k_dim ** -0.5, state, inplace_final_state=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, is_h0_transposed=True,
        )
        state = native_states[-1:].clone()
        outputs.append(result)
    return torch.cat(outputs, dim=1), state.transpose(-1, -2).contiguous() if output_final_state else None


def chunk(query, key, value, g, beta, initial_state=None, output_final_state=False,
          use_qk_l2norm_in_kernel=False, *, cu_seqlens=None, **kwargs):
    kernel = recurrent if query.shape[1] and query.device.type == "cuda" and query.dtype == torch.bfloat16 and query.shape[0] == 1 and cu_seqlens is None else REFERENCE_CHUNK
    return kernel(query, key, value, g=g, beta=beta, initial_state=initial_state,
                  output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                  cu_seqlens=cu_seqlens, **kwargs)


def experts(self, hidden_states, top_k_index, top_k_weights):
    tokens, width = hidden_states.shape
    top_k = top_k_index.shape[-1]
    if hidden_states.device.type != "cuda" or hidden_states.dtype != torch.bfloat16:
        return REFERENCE_EXPERTS(self, hidden_states, top_k_index, top_k_weights)
    block = 768 // top_k
    if tokens > block:
        return torch.cat([
            experts(self, states, indices, weights)
            for states, indices, weights in zip(hidden_states.split(block), top_k_index.split(block), top_k_weights.split(block))
        ])

    ids = top_k_index.to(torch.int32).contiguous()
    if tokens <= 16 and hasattr(self, "_fused_gate_up"):
        indices, lod, _ = torch.ops.xspeedgate_ops.moe_pre_small(
            ids, self.num_experts, index_have_neg=False, sort_mode=False, x=hidden_states
        )
        active = torch.ops.xspeedgate_ops.moe_active_expert_balance(ids, self.num_experts, False)
        output = torch.ops.xspeedgate_ops.fused_moe(
            hidden_states.half(), self._fused_gate_up, self._fused_down, top_k_weights.half(),
            lod, indices, active,
        )
        return output.sum(dim=1).to(hidden_states.dtype)

    sorted_indices, lod, expanded = torch.ops.xspeedgate_ops.moe_pre_small(
        ids, self.num_experts, index_have_neg=False, sort_mode=True, x=hidden_states.contiguous()
    )
    device = hidden_states.device
    intermediate = torch.empty((tokens, top_k, 2 * self.intermediate_dim), device=device, dtype=hidden_states.dtype)
    kunlun_ops.moe_fc(expanded.reshape(-1, width), self.gate_up_proj, lod, sorted_indices, top_k, intermediate,
                      topk_ids=ids)
    gate, up = intermediate.chunk(2, dim=-1)
    activated = (F.silu(gate) * up).contiguous().view(-1, self.intermediate_dim)
    values = torch.empty((tokens, top_k, width), device=device, dtype=hidden_states.dtype)
    kunlun_ops.moe_fc(activated, self.down_proj, lod, sorted_indices, top_k, values, topk_ids=ids)
    output = torch.empty_like(hidden_states)
    scales = torch.ones((tokens, top_k), dtype=torch.float32, device=device)
    kunlun_ops.moe_post(values, sorted_indices.view(tokens, top_k), top_k_weights.float().contiguous(), scales, output)
    return output


def install(*, use_experts=False):
    qwen4.torch_recurrent_gated_delta_rule = recurrent
    qwen4.torch_chunk_gated_delta_rule = chunk
    if use_experts:
        qwen4.Qwen4MoeTextExperts.forward = experts

def prepare_fused_moe(model):
    if os.environ.get("QWEN4_FUSED_MOE") != "1":
        return
    for module in model.modules():
        if isinstance(module, qwen4.Qwen4MoeTextExperts):
            module._fused_gate_up = module.gate_up_proj.detach().half()
            module._fused_down = module.down_proj.detach().half()
