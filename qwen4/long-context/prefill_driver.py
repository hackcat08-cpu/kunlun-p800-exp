import json, os, sys, time
from pathlib import Path
import torch
from transformers.cache_utils import StaticCache
from qwen4_xpu_inference import DEVICE,load_model
import qwen4_xpu_long as long
from long_index import eager,tiled_attention
root=Path("/bench")
def now(): return time.perf_counter()
def record(**data): print(json.dumps(data,ensure_ascii=False),flush=True)
def sync():
    for i in range(4): torch.cuda.synchronize(i)
def main():
    model,tok=load_model()
    long.sparse_indices=eager
    long.gathered_attention=tiled_attention
    req=json.loads((root/"request.json").read_text())
    ids=tok.apply_chat_template(req["messages"],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt",enable_thinking=False).input_ids.to(DEVICE)
    n=ids.shape[1]
    assert n==262144
    capacity=n+768
    cache=StaticCache(config=model.config.text_config,max_cache_len=capacity)
    
    saved=[]
    def run(tokens,offset):
        end=offset+tokens.shape[1]
        pos=torch.arange(offset,end,device=DEVICE).view(1,1,-1).expand(3,1,-1)
        flag=long.request_end.set(end)
        try:
            return model(input_ids=tokens,position_ids=pos,attention_mask={"indexed_attention":torch.arange(offset,end+1,device=DEVICE)[None],"linear_attention":None},cache=cache,use_cache=True,logits_to_keep=1).logits
        finally: long.request_end.reset(flag)
    step=192; t0=now()
    for offset in range(0,n,step):
        if offset+2048+step>=n:
            hook=model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(lambda _,args:saved.append(args[0].detach().cpu()))
        else: hook=None
        try: logits=run(ids[:,offset:offset+step],offset)
        finally:
            if hook is not None: hook.remove()
        end=min(n,offset+step)
        if end==n or offset==0 or (offset//step)%64==63:
            sync();record(event="prefill",tokens=end,seconds=round(now()-t0,3))
    history=torch.cat(saved,dim=1)[:,-2048:].contiguous()
    # Persist the actual prefix once so decode candidates can use identical model state.
    sync();first=logits[:,-1].argmax(-1,keepdim=True)
    out=root/"prefix.pt"
    torch.save(dict(cache=cache,history=history,first=first.cpu(),tail=ids[:,-2048:].cpu(),length=n),str(out)+".tmp")
    os.replace(str(out)+".tmp",out)
    record(event="saved",bytes=out.stat().st_size)
    import decode_driver
    decode_driver.benchmark(model,tok,cache,history,first,ids[:,-2048:],n)
with torch.inference_mode(): main()
