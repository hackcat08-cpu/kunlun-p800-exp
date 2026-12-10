import torch
from sglang_kunlun.kernels.dsv4_torch_shim import _make_prefill_plan_torch,_compress_forward_c128_torch
from sglang_kunlun.hooks.jit_kernel.dsv4.compress import _make_decode_plan_torch
class P:
 def __init__(self,raw,decode=False):self.raw=raw;self.is_decode=decode;self.compress_ratio=128
 def __getitem__(self,i):return self.raw[i]
r2t=torch.arange(1024,dtype=torch.int32).reshape(1,-1);f2s=torch.arange(1024,dtype=torch.int64);req=torch.tensor([0])
c,w=_make_prefill_plan_torch(128,req,torch.tensor([142]),torch.tensor([142]),r2t,f2s,256,128,142)
assert w.shape[0]==14
state=torch.zeros(4,128,4);ape=torch.zeros(128,2);x=torch.zeros(142,4);x[:,:2]=torch.arange(142).reshape(-1,1)
_compress_forward_c128_torch(state,x,ape,P((128,c,w)),head_dim=2)
assert torch.equal(state.reshape(-1,4)[:14,:2],x[128:142,:2])
for pos in range(142,256):
 d=_make_decode_plan_torch(128,req,r2t,f2s,torch.tensor([pos+1]),256,128)
 assert d.view(torch.int32)[0,1]==pos%128
 out=_compress_forward_c128_torch(state,torch.tensor([[pos,pos,0.,0.]]),ape,P((128,d),True),head_dim=2)
assert torch.allclose(out,torch.full_like(out,191.5)),out
print('PASS C128 prefill tail + decode slots + boundary compression mean',flush=True)
