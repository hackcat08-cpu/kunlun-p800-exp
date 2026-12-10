from time import perf_counter
import torch, xspeedgate_ops
with torch.inference_mode():
    width=6; n=65536+192
    x=torch.randn(width,n,device="cuda",dtype=torch.float32)
    out=torch.empty(width,512,device="cuda",dtype=torch.int32)
    starts=torch.zeros(width,device="cuda",dtype=torch.int32)
    ends=starts+65536+torch.arange(width,device="cuda",dtype=torch.int32)//4
    def native():
        return torch.ops.xspeedgate_ops.topk_per_row(x,out,width,n,1,512,starts,ends,None,None)
    mask=torch.arange(n,device="cuda")[None]>=ends[:,None]
    def ref(): return x.masked_fill(mask,-torch.inf).topk(512).indices
    r=ref().sort(-1).values
    print("intersection",(native().long().sort(-1).values==r).float().mean().item(),flush=True)
    for name,call in [("torch",ref),("native",native)]:
        for _ in range(3): call()
        torch.cuda.synchronize(); start=perf_counter()
        for _ in range(50): call()
        torch.cuda.synchronize();print(name,(perf_counter()-start)*20,"ms",flush=True)
