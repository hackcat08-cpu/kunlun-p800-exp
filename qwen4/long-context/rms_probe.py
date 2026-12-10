from rms_fusion import norm
from qwen4_xpu_fast import Graph
import torch,time
torch.manual_seed(163)
for rows,n,g,mode in [(16,8192,2048,0),(4,8192,8192,0),(128,128,128,1),(64,256,256,0)]:
    x=torch.randn(rows,n,dtype=torch.bfloat16,device="cuda");w=torch.randn(n,device="cuda");gate=torch.randn_like(x)
    def ref(x,gate):
        b=x.float().unflatten(-1,(-1,g))
        z=(b*(b.square().mean(-1,keepdim=True)+1e-6).rsqrt()).flatten(-2)
        if mode:return ((z.bfloat16()*w.bfloat16()).float()*gate.float().sigmoid()).bfloat16()
        return (z*w).bfloat16()
    if mode:w=w.bfloat16().float()
    def fused(x,gate):return norm(x,w,g,1e-6,gate if mode else None,mode)
    args=(x,gate);gr=Graph(fused,args)
    a=gr(-x,-gate).float();b=ref(-x,-gate).float()
    error=((a-b).square().mean()/b.square().mean()).sqrt().item()
    assert error<0.004,(error,rows,n,g)
    times=[]
    for f in (Graph(ref,args),gr):
        for _ in range(4):f(*args)
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(80):f(*args)
        torch.cuda.synchronize();times.append((time.perf_counter()-t)*12.5)
    print(rows,n,g,mode,error,times,flush=True)
