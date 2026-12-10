"""Run QSA as paged attention with one four-token compression group per physical KV page."""
from contextvars import ContextVar
import torch,kunlun_ops
from qwen4_xpu_long import request_end
from long_index import tiled_attention
active=ContextVar("qwen4_paged_prefill_state",default=None)
def attention(layer,query,key,value,indices):
    buffers=active.get()
    end=request_end.get()
    if buffers is None or end is None or query.shape[0]!=1:
        return tiled_attention(layer,query,key,value,indices)
    group=layer.indexer.compress_ratio
    width=query.shape[2]
    start=end-width
    device=query.device
    slots=torch.arange(start,end,device=device)
    if layer.layer_idx not in buffers:
        b,h,capacity,d=key.shape
        shape=((capacity+group-1)//group,h,group,d)
        buffers[layer.layer_idx]=(key.new_empty(shape),value.new_empty(shape))
        # Resume a cached prefill by materializing the retained KV pages for this layer.
        if start:
            if start % group:
                raise RuntimeError("Cached prefill must start at a full page boundary")
            for source, destination in zip((key,value),buffers[layer.layer_idx]):
                cached=source[0,:,:start].unflatten(1,(-1,group)).transpose(0,1)
                destination[:start//group].copy_(cached)
    keys,values=buffers[layer.layer_idx]
    page,within=slots//group,slots%group
    keys[page,:,within,:]=key[0,:,start:end].transpose(0,1)
    values[page,:,within,:]=value[0,:,start:end].transpose(0,1)
    budget=layer.indexer.token_budget
    counts=slots+1
    if end<=budget:
        n_pages=(end+group-1)//group
        table=torch.arange(n_pages,device=device,dtype=torch.int32)[None].expand(width,-1).contiguous()
    else:
        # For queries with a full budget the indexer returns the 512 selected pages followed by the tail.
        chosen=(indices[0,:,:-(group-1):group]//group).clamp_min(0)
        pages=torch.cat((chosen,(counts//group)[:,None]),dim=1)
        if start<budget:
            early=torch.arange(pages.shape[-1],device=device)[None]
            pages=torch.where((counts<=budget)[:,None],early,pages)
        table=pages.int().contiguous()
    cpu_count=torch.arange(start+1,end+1,dtype=torch.int32)
    lens_cpu=torch.where(cpu_count<=budget,cpu_count,budget+cpu_count%group)
    lens=lens_cpu.to(device)
    q=query[0].transpose(0,1).contiguous()
    result=torch.empty_like(q)
    kunlun_ops.decode_paged_attention(q,keys,values,lens_cpu,lens,table,result,alpha=layer.scaling)
    return result.reshape(1,width,-1)
