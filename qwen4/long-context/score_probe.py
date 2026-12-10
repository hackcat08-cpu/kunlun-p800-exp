from time import perf_counter
import torch
from types import SimpleNamespace
from long_index import group_scores
torch.manual_seed(1103)
q=torch.randn(1,6,4,128,device="cuda",dtype=torch.bfloat16)
k=torch.randn(1,65728,128,device="cuda",dtype=q.dtype)
kf=k.float()
pos=torch.arange(262144,262150,device="cuda")
idx=SimpleNamespace(compress_ratio=4,token_budget=2048)
def exact(): return group_scores(idx,q,kf,pos)[0]
def bf():
    s=(q.view(-1,128)@k[0].T).float().reshape(6,4,-1).relu_().sum(1)/(128**.5)
    return s.masked_fill_(torch.arange(k.shape[1],device=q.device)>=(pos[:,None]+1)//4,-torch.inf)
scores=exact(); b=bf()
a=scores.topk(512).indices.cpu().tolist()
other=b.topk(512).indices.cpu().tolist()
print("mean group overlap",sum(len(set(x)&set(y)) for x,y in zip(a,other))/(6*512),flush=True)
for name,fn in [("fp32-scores",exact),("bf16-scores",bf),("topk",lambda:scores.topk(512))]:
    for _ in range(3):fn()
    torch.cuda.synchronize(); t=perf_counter()
    for _ in range(40):fn()
    torch.cuda.synchronize(); print(name,1000*(perf_counter()-t)/40,flush=True)
