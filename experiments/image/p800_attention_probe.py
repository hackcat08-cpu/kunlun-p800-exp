import json,time,torch
import torch.nn.functional as F
torch.set_num_threads(4)
q=torch.randn(1,24,512,128,device='cuda',dtype=torch.bfloat16)
k=torch.randn_like(q);v=torch.randn_like(q)
with torch.inference_mode():
    for _ in range(3):y=F.scaled_dot_product_attention(q,k,v)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        y=F.scaled_dot_product_attention(q,k,v);torch.cuda.synchronize()
    ref=F.scaled_dot_product_attention(q.float().cpu(),k.float().cpu(),v.float().cpu())
    print(json.dumps({'max_abs':(y.float().cpu()-ref).abs().max().item(),'attention_ops':[x.key for x in prof.key_averages() if any(w in x.key.lower() for w in ['attention','softmax','bmm'])],'flash_sdp_enabled':torch.backends.cuda.flash_sdp_enabled()}))
