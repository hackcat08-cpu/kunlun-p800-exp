import torch,kunlun_ops
from time import perf_counter
torch.manual_seed(211)
n=8192; t=6; h=16; g=2; d=256; page=4; budget=2048
dev="cuda"
def rnd(*shape): return torch.randn(shape,device=dev,dtype=torch.bfloat16)
q=rnd(t,h,d); k=rnd(n//page,g,page,d); v=rnd(n//page,g,page,d)
pages=torch.cat([torch.randperm(n//page-1,device=dev)[:budget//page][None] for _ in range(t)],0).int()
pages=torch.cat((pages,torch.full((t,1),n//page-1,device=dev,dtype=pages.dtype)),1).contiguous()
lens=budget+torch.arange(t,dtype=torch.int32)%page
lengths=lens.to(dev)
out=torch.empty_like(q)
oracle=[]
for i in range(t):
    ks=k[pages[i].long()].transpose(1,2).reshape(-1,g,d)[:lens[i]].transpose(0,1).float()
    vs=v[pages[i].long()].transpose(1,2).reshape(-1,g,d)[:lens[i]].transpose(0,1).float()
    prob=((q[i].view(g,h//g,d).float()@ks.transpose(1,2))*d**-.5).softmax(-1)
    oracle.append((prob@vs).reshape(h,d))
oracle=torch.stack(oracle)
def run():
    kunlun_ops.decode_paged_attention(q,k,v,lens,lengths,pages,out,alpha=d**-.5)
print("start",flush=True)
run(); torch.cuda.synchronize()
print("cosine",torch.nn.functional.cosine_similarity(out.float().flatten(),oracle.flatten(),dim=0).item(),"max_error",(out.float()-oracle).abs().max().item(),flush=True)
start=perf_counter()
for _ in range(50): run()
torch.cuda.synchronize();print("ms",(perf_counter()-start)*20,flush=True)
