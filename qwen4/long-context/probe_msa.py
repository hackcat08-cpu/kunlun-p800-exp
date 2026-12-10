import torch,kunlun_ops
p=64; n=8192; t=1; h=16; g=2; d=256; k=512; group=4
torch.manual_seed(837)
dev="cuda:0"
def tensor(*shape): return torch.randn(shape,device=dev,dtype=torch.bfloat16)
q=tensor(t,h,d); keys=tensor(n//p,g,p,d); values=tensor(n//p,g,p,d)
tables=torch.arange(n//p,device=dev,dtype=torch.int32)[None]
idx=torch.randperm(n//group,device=dev)[:k].int().view(1,1,-1).expand(t,g,-1).contiguous()
out=torch.empty_like(q)
ql=torch.tensor([0,t],dtype=torch.int32); kl=torch.tensor([0,n],dtype=torch.int32)
flat=(idx[0,0,:,None]*group+torch.arange(group,device=dev)).flatten().long()
ks=keys.transpose(1,2).reshape(n,g,d)[flat].transpose(0,1)
vs=values.transpose(1,2).reshape(n,g,d)[flat].transpose(0,1)
prob=((q.reshape(g,h//g,d).float() @ ks.transpose(1,2).float())*d**-.5).softmax(-1)
expected=(prob @ vs.float()).reshape_as(q)
print("launch",flush=True)
kunlun_ops.msa_sparse_attention(q,keys,values,tables,ql,ql.to(dev),kl,kl.to(dev),idx,out,k,group,1,h,g,d,d,t,n,n//p,p,d**-.5,-1)
torch.cuda.synchronize()
print("error", (out.float()-expected).abs().max().item(), "cos",torch.nn.functional.cosine_similarity(out.float().flatten(),expected.flatten(),dim=0).item(),flush=True)
