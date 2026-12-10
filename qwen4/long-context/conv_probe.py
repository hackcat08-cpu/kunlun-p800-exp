import torch,time
from native_conv import fused,original
torch.manual_seed(216)
for t,dilation in [(10,1),(15,3),(196,1),(201,3)]:
    x=torch.randn(1,8192,t,device="cuda",dtype=torch.bfloat16)
    w=torch.randn(8192,4,device="cuda",dtype=x.dtype)
    opts=dict(activation="silu",dilation=dilation)
    ref=original(x,w,**opts)
    output=fused(x,w,**opts)
    print(t,dilation,"relative RMS",((ref.float()-output.float()).square().mean()/ref.float().square().mean()).sqrt().item(),flush=True)
    for f in (original,fused):
        for _ in range(3): f(x,w,**opts)
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(30): f(x,w,**opts)
        torch.cuda.synchronize(); print("kunlun" if f is fused else "reference",(time.perf_counter()-start)*1000/30,flush=True)
