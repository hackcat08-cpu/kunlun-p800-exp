import torch
from tp_gdn import pack
from qwen4_xpu_fast import Graph
torch.cuda.set_device(2)
for width in (1,3,4,5,16):
    x=torch.randn(1,width+3,2048,device="cuda:2",dtype=torch.bfloat16)
    inp=x[:,3:]
    f=Graph(pack,(inp,))
    result=f(-inp)
    q,k,v=(-inp).split([512,512,1024],-1)
    ref=(q.unflatten(-1,(4,128)).repeat_interleave(2,2),k.unflatten(-1,(4,128)).repeat_interleave(2,2),v.unflatten(-1,(8,128)))
    assert all(torch.equal(a,b) for a,b in zip(result,ref))
    print("gdn pack exact",width,flush=True)
