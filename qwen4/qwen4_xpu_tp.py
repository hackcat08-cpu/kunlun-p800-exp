"""Four-rank tensor sharding for Qwen4 text inference."""
from functools import wraps

import torch
import torch.distributed as dist


def select(n, rank, world):
    if n % world:
        raise ValueError(f"Dimension {n} cannot be split over {world} ranks")
    block = n // world
    return slice(rank * block, (rank + 1) * block)


def weights(module, rows=slice(None), columns=slice(None)):
    value = module.weight[rows, columns].contiguous()
    module.weight = torch.nn.Parameter(value, requires_grad=False)
    module.out_features, module.in_features = value.shape
    if module.bias is not None:
        module.bias = torch.nn.Parameter(module.bias[rows].contiguous(), requires_grad=False)


def reduced(module):
    original = module.forward

    @wraps(original)
    def forward(*args, **kwargs):
        value = original(*args, **kwargs)
        dist.all_reduce(value)
        return value

    module.forward = forward


def split_linear_attention(layer, rank, world):
    k_heads = layer.num_k_heads
    v_heads = layer.num_v_heads
    key = select(layer.key_dim, rank, world)
    value = select(layer.value_dim, rank, world)
    value_head = select(v_heads, rank, world)
    qkv = torch.cat((
        torch.arange(key.start, key.stop),
        torch.arange(layer.key_dim + key.start, layer.key_dim + key.stop),
        torch.arange(2 * layer.key_dim + value.start, 2 * layer.key_dim + value.stop),
    ))
    weights(layer.in_proj_qkv, rows=qkv)
    weights(layer.in_proj_z, rows=value)
    weights(layer.in_proj_a, rows=value_head)
    weights(layer.in_proj_b, rows=value_head)
    weights(layer.out_proj, columns=value)
    reduced(layer.out_proj)
    layer.A_log = torch.nn.Parameter(layer.A_log[value_head].contiguous(), requires_grad=False)
    layer.dt_bias = torch.nn.Parameter(layer.dt_bias[value_head].contiguous(), requires_grad=False)
    layer.num_k_heads = k_heads // world
    layer.num_v_heads = v_heads // world
    layer.key_dim //= world
    layer.value_dim //= world
    layer.conv_dim = len(qkv)
    conv = layer.conv1d
    conv.weight = torch.nn.Parameter(conv.weight[qkv].contiguous(), requires_grad=False)
    conv.in_channels = conv.out_channels = conv.groups = layer.conv_dim
    if conv.bias is not None:
        conv.bias = torch.nn.Parameter(conv.bias[qkv].contiguous(), requires_grad=False)


def split_short_attention(layer, config, rank, world):
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = layer.head_dim
    if q_heads % world or world % kv_heads:
        raise ValueError("Unsupported query and KV head counts for this tensor-parallel plan")
    kv_index = rank // (world // kv_heads)
    weights(layer.q_proj, rows=select(q_heads * 2 * head_dim, rank, world))
    weights(layer.k_proj, rows=slice(kv_index * head_dim, (kv_index + 1) * head_dim))
    weights(layer.v_proj, rows=slice(kv_index * head_dim, (kv_index + 1) * head_dim))
    weights(layer.o_proj, columns=select(q_heads * head_dim, rank, world))
    reduced(layer.o_proj)
    layer.num_key_value_groups = q_heads // world


def split_experts(block, rank, world):
    routed = block.experts
    width = routed.intermediate_dim
    span = select(width, rank, world)
    gate, up = routed.gate_up_proj.split(width, dim=1)
    w13 = torch.cat((gate[:, span], up[:, span]), dim=1)
    routed.gate_up_proj = torch.nn.Parameter(w13, requires_grad=False)
    routed.down_proj = torch.nn.Parameter(routed.down_proj[..., span].contiguous(), requires_grad=False)
    routed.intermediate_dim //= world
    shared = block.shared_expert
    activations = select(shared.gate_proj.out_features, rank, world)
    weights(shared.gate_proj, rows=activations)
    weights(shared.up_proj, rows=activations)
    weights(shared.down_proj, columns=activations)
    reduced(block)


def split_mixer(module, rank, world):
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    span = select(down.out_features, rank, world)
    weights(down, rows=span)
    weights(up, columns=span)
    reduced(up)


def shard_and_place(model, rank, world, device):
    text = model.model.language_model
    for layer in text.layers:
        if layer.layer_type == "linear_attention":
            split_linear_attention(layer.linear_attn, rank, world)
        else:
            split_short_attention(layer.self_attn, text.config, rank, world)
        split_experts(layer.mlp, rank, world)
        split_mixer(layer.attn_hyper_connection, rank, world)
        split_mixer(layer.mlp_hyper_connection, rank, world)
    split_mixer(text.hyper_connection_mixer, rank, world)
    table_owner = text.layers[1].ple.ple_embedding
    table = table_owner.ngram_embedding
    table_owner.ngram_embedding = None
    try:
        model.to(device)
    finally:
        table_owner.ngram_embedding = table
