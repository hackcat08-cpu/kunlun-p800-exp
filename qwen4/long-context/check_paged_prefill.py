import torch
from types import SimpleNamespace
from qwen4_xpu_long import request_end,gathered_attention
from paged_prefill import attention,active
from long_index import select
torch.manual_seed(17)
dev="cuda"
n=2500
d=256
k=torch.randn(1,2,n,d,device=dev,dtype=torch.bfloat16)
v=torch.randn_like(k)
idx=SimpleNamespace(compress_ratio=4,token_budget=2048)
layer=SimpleNamespace(layer_idx=3,indexer=idx,scaling=d**-.5)
active.set({})
for start in range(0,2304,192):
    t=192;end=start+t;request_end.set(end)
    q=torch.randn(1,16,t,d,device=dev,dtype=k.dtype)
    raw_q=torch.randn(1,t,4,128,device=dev)
    raw_k=torch.randn(1,(end+3)//4,128,device=dev)
    ids=select(idx,raw_q,raw_k,torch.arange(start,end,device=dev))
    out=attention(layer,q,k,v,ids)
    for j in (0,1,2,3,127,191):
        ref=gathered_attention(layer,q[:,:,j:j+1],k,v,ids[:,j:j+1]).float()
        err=((ref-out[:,j:j+1].float()).square().mean()/ref.square().mean()).sqrt().item()
        if err>0.02 or not torch.isfinite(out[:,j]).all().item(): raise AssertionError((start,j,err))
print("72 probes matched reference within 2% relative RMS including the crossing of the QSA budget",flush=True)
