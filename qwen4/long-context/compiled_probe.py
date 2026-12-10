import torch,time
from compiled_qsa import reduce
from qwen4_xpu_fast import Graph
torch.manual_seed(9011)
for n in (513,65536,65728):
    x=torch.randn(6,4,n,device="cuda:0")
    slots=torch.arange(4*n-12,4*n-6,device=x.device)
    def ref(raw,position):
        score=raw.relu().sum(1)/(128**.5)
        return score.masked_fill(torch.arange(n,device=raw.device)>=(position[:,None]+1)//4,-torch.inf)
    def check(actual,expected):
        assert torch.equal(actual.isneginf(),expected.isneginf())
        difference=(actual.masked_fill(actual.isneginf(),0)-expected.masked_fill(expected.isneginf(),0)).abs().max().item()
        assert difference<1.e-5,difference
        print("groups",n,"max error",difference,flush=True)
    check(reduce(x,slots),ref(x,slots))
    graph=Graph(reduce,(x,slots))
    check(graph(-x,slots-4),ref(-x,slots-4))
    for f in (ref,reduce):
        for _ in range(4):f(x,slots)
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(60):f(x,slots)
        torch.cuda.synchronize(); print(f.__name__,(time.perf_counter()-t)*1000/60,"ms",flush=True)
