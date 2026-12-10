"""QSA selection for batch-one, unpadded text and graph-replayed verification."""
import torch
import os
from torch.nn import functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from qwen4_xpu_long import gathered_attention

def project(indexer, hidden, emb):
    b,t,_ = hidden.shape
    shape = (b,t,-1,indexer.index_head_dim)
    cos,sin=emb
    query,key=indexer.index_qk_proj(hidden).split((indexer.index_n_heads*indexer.index_head_dim,
                                                   indexer.index_kv_heads*indexer.index_head_dim),dim=-1)
    query=q4.apply_rotary_pos_emb(indexer.q_layernorm(query.reshape(shape)),cos=cos,sin=sin,unsqueeze_dim=2)
    return query,torch.cat((key,cos,sin),dim=-1)

def pool(indexer, groups, rope_dim):
    key,cos,sin=groups.split([indexer.index_head_dim,rope_dim,rope_dim],dim=-1)
    key=indexer.k_layernorm(key.float().mean(dim=2).to(key.dtype))
    return q4.apply_rotary_pos_emb(key.unsqueeze(2),cos=cos[:,:,0],sin=sin[:,:,0],unsqueeze_dim=2).squeeze(2)

def group_scores(indexer, query, keys, slots):
    group=indexer.compress_ratio
    t=query.shape[1]
    d=query.shape[-1]
    if keys.dtype==torch.bfloat16 and t<=16 and os.getenv("TP_BF16_QSA","0")=="1":
        from score_native import scores as project_scores
        scores=project_scores(query,keys)
    else:
        scores=F.linear(query.reshape(-1,d).float(),keys.reshape(-1,d).float()).reshape(t,query.shape[2],-1)
    counts=(slots+1).view(t,1)
    complete=counts//group
    if os.getenv("QSA_COMPILED","0")=="1" and t<=16 and query.shape[2:]==(4,128) and group==4:
        from compiled_qsa import reduce
        return reduce(scores.contiguous(),slots.contiguous()),complete,counts
    scores=scores.relu_().sum(1)/(d**0.5)
    invalid=torch.arange(keys.shape[1],device=slots.device)>=complete
    scores.masked_fill_(invalid,-torch.inf)
    return scores,complete,counts

def select(indexer,query,keys,slots):
    group=indexer.compress_ratio
    scores,complete,counts=group_scores(indexer,query,keys,slots)
    chosen=q4.select_topk_indices(scores,indexer.token_budget//group)
    offsets=torch.arange(group,device=slots.device)
    idx=(chosen[...,None]*group+offsets).flatten(-2).clamp_min_(-1)
    tail=complete*group+offsets[:-1]
    return torch.cat((idx,tail.masked_fill(tail>=counts,-1)),dim=-1).unsqueeze(0)

def eager(indexer, hidden, emb, mask, cache, end):
    width=hidden.shape[1]
    query,raw=project(indexer,hidden,emb)
    group=indexer.compress_ratio
    groups,tail=q4.prepare_compression_groups(raw,mask,group,cache.get_compression_tail(indexer.layer_idx))
    pooled=pool(indexer,groups,emb[0].shape[-1])
    state=cache.layers[indexer.layer_idx]
    if "indexer" not in state.compressed_states:
        capacity=(state.max_cache_len+group-1)//group
        state.compressed_states["indexer"]=pooled.new_zeros((1,capacity,pooled.shape[-1]))
    keys=cache.update_compressed_states(pooled,indexer.layer_idx,mask,width,
                                        group_size=group,tail=tail,groups=groups)
    slots=torch.arange(end-width,end,device=hidden.device)
    return select(indexer,query,keys[:,:(end+group-1)//group],slots)

def tiled_attention(layer,query,key,value,indices):
    # Retrieve selected KV rows for a bounded number of queries at a time.
    blocks=[]
    for start in range(0,query.shape[2],32):
        block=slice(start,start+32)
        blocks.append(gathered_attention(layer,query[:,:,block],key,value,indices[:,block]))
    return blocks[0] if len(blocks)==1 else torch.cat(blocks,dim=1)
