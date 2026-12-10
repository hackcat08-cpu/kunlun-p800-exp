"""Full prefill and verified greedy decoding, keeping request-specific graphs and KV state isolated."""
import time
import os
import torch
from transformers.cache_utils import StaticCache
import qwen4_xpu_long as long
from decode_driver import benchmark
from long_index import eager
import paged_prefill
reference=long.generate
def use_optimized(model,inputs,limit,temperature,chunk_size=192,reserve_context=None):
    if os.getenv("QSA_DEVICE_PLE","0")=="1":
        from device_ple import install as install_device_ple
        install_device_ple(model)
    n=inputs.shape[1]
    if reserve_context or temperature or n<4096 or limit<8 or limit>4096 or n>524288:
        return reference(model,inputs,limit,temperature,chunk_size=chunk_size,reserve_context=reserve_context)
    start=time.perf_counter()
    device=inputs.device
    depth=model.speculative.depth
    capacity=((n+limit+depth+1023)//1024)*1024
    cache=StaticCache(config=model.config.text_config,max_cache_len=capacity)
    window=min(2048,n)
    saved=[]
    ctx=paged_prefill.active.set({})
    try:
        for offset in range(0,n,chunk_size):
            end=min(n,offset+chunk_size)
            hook=None
            if end>n-window:
                hook=model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(
                    lambda _,args: saved.append(args[0].detach()))
            counts=torch.arange(offset,end+1,device=device)
            positions=counts[:-1].view(1,1,-1).expand(3,1,-1)
            flag=long.request_end.set(end)
            try:
                logits=model(input_ids=inputs[:,offset:end],position_ids=positions,
                             attention_mask={"indexed_attention":counts[None],"linear_attention":None},
                             cache=cache,use_cache=True,logits_to_keep=1).logits
            finally:
                long.request_end.reset(flag)
                if hook is not None: hook.remove()
        first=logits[:,-1].argmax(-1,keepdim=True)
        first.item()
        history=torch.cat(saved,dim=1)[:,-window:]
        prefill=time.perf_counter()-start
    finally: paged_prefill.active.reset(ctx)
    ids,stats=benchmark(model,None,cache,history,first,inputs[:,-window:],n,limit=limit,emit_metrics=False)
    return ids,{"prefill_s":round(prefill,3),**stats}
def install():
    original_indices=long.sparse_indices
    original_attention=long.gathered_attention
    def indices(*args,**kwargs):
        return (eager if paged_prefill.active.get() is not None else original_indices)(*args,**kwargs)
    def attention(*args,**kwargs):
        return (paged_prefill.attention if paged_prefill.active.get() is not None else original_attention)(*args,**kwargs)
    long.sparse_indices=indices
    long.gathered_attention=attention
    long.generate=use_optimized
