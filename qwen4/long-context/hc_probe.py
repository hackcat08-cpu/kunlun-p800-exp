import torch,time
from hc_fusion import mix,add
from qwen4_xpu_fast import Graph
torch.manual_seed(69)
def refmix(x,g):return (g.sigmoid()*x).unflatten(-1,(4,2048)).mean(-2)
def refadd(x,v,w):return x+(v.unsqueeze(-2)*w.unsqueeze(-1)).flatten(-2)
for count in (1,4,8,16):
    def rnd(d):return torch.randn(1,count,d,device="cuda",dtype=torch.bfloat16)
    x=rnd(8192);g=rnd(8192);v=rnd(2048);w=rnd(4)
    for f,ref,args in [(mix,refmix,(x,g)),(add,refadd,(x,v,w))]:
        graph=Graph(f,args)
        actual=graph(*args).float();baseline=ref(*args).float()
        err=((actual-baseline).square().mean()/baseline.square().mean()).sqrt().item()
        assert err<0.007,(f.__name__,count,err)
        other=tuple(-a for a in args)
        actual=graph(*other).float();baseline=ref(*other).float()
        err=((actual-baseline).square().mean()/baseline.square().mean()).sqrt().item()
        assert err<0.007,err
        measured=[]
        for fn in (Graph(ref,args),graph):
            for _ in range(3):fn(*args)
            torch.cuda.synchronize();t=time.perf_counter()
            for _ in range(40):fn(*args)
            torch.cuda.synchronize();measured.append((time.perf_counter()-t)*25)
        print(count,f.__name__,err,"graph ms (ref, fused)",measured,flush=True)
