"""Partition the draft layer across the same four TP ranks used by the verifier."""
from copy import copy
import torch
import torch.distributed as dist
import qwen4_xpu_tp as tp
from qwen4_kunlun_kernels import prepare_fused_moe
from qwen4_int8_linear import prepare_linears
def install(draft,rank,quantize=False):
    layer=draft.model.layers[0]
    exp=layer.mlp.experts
    del exp._fused_gate_up,exp._fused_down
    tp.split_short_attention(layer.self_attn,draft.config,rank,4)
    tp.split_experts(layer.mlp,rank,4)
    prepare_fused_moe(draft.model)
    draft.config=copy(draft.config)
    draft.config.num_key_value_heads=1
    if quantize:
        prepare_linears(draft.model)
        m=layer.self_attn.o_proj
        if m.weight.numel()>=2000000 and not any(s%64 for s in m.weight.shape):
            small=m.forward
            def forward(value):
                y=small(value)
                if value.numel()<=16*value.shape[-1]:dist.all_reduce(y)
                return y
            m.forward=forward
