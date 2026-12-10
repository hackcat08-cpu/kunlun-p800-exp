"""Seed the one-layer draft's KV cache without evaluating its unused query, attention output or MoE."""
import torch
from qwen4_xpu_fast import Graph
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from true_draft import pair_input

def install(draft):
    def write(tokens,history,slots,store):
        mixed,pos=pair_input(draft,tokens,history,slots)
        layer=draft.model.layers[0]
        hidden,_,_=layer.attn_hyper_connection(mixed)
        attn=layer.self_attn
        shape=(1,tokens.shape[-1],-1,attn.head_dim)
        key=attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1,2)
        val=attn.v_proj(hidden).view(shape).transpose(1,2)
        key=q4.apply_rotary_pos_emb(key,cos=pos[0],sin=pos[1])
        store.index=slots
        store.update(key,val,0)
        return key
    def prefill(tokens,history,bucket):
        if bucket not in draft.graphs:draft.graphs[bucket]=(None,draft.make_cache(bucket))
        slots=torch.arange(tokens.shape[-1],device=draft.device)
        write(tokens.to(draft.device),history.to(draft.device),slots,draft.graphs[bucket][1])
    def commit(tokens,history,offset,bucket):
        slots=torch.arange(offset-1,offset-1+tokens.shape[1],device=draft.device)
        inputs=(tokens.to(draft.device),history.to(draft.device),slots)
        key=bucket,tokens.shape[1]
        if key not in draft.seed_graphs:
            store=draft.graphs[bucket][1]
            draft.seed_graphs[key]=Graph(lambda ids,prev,index:write(ids,prev,index,store),inputs)
        draft.seed_graphs[key](*inputs)
    draft.prefill=prefill
    draft.commit_tail=commit
