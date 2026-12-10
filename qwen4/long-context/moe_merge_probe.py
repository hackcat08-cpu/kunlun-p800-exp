import torch,time
from moe_merge import combine
from qwen4_xpu_fast import Graph
torch.cuda.set_device(1)
for rows in (1,3,4,8,16):
    parts=torch.randn(rows,8,2048,device="cuda:1",dtype=torch.float16)*.1
    sh=torch.randn(rows,2048,device="cuda:1",dtype=torch.bfloat16)*.1
    gate=torch.randn(rows,1,device="cuda:1",dtype=torch.bfloat16)
    args=(parts,sh,gate)
    def ref(p,s,g):return p.sum(1).bfloat16()+s*g.sigmoid()
    a=Graph(ref,args);b=Graph(combine,args)
    aa=a(*args);bb=b(*args)
    abs_err=(aa.float()-bb.float()).abs()
    print("accuracy",rows,abs_err.max().item(),(aa!=bb).sum().item(),flush=True)
    for f in (a,b):
        for _ in range(10):f(*args)
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(100):f(*args)
        torch.cuda.synchronize();print("us",rows,(time.perf_counter()-t)*1e4,flush=True)
