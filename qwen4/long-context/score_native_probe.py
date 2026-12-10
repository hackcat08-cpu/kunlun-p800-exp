import time
import torch
import kunlun_ops
from qwen4_xpu_fast import Graph
torch.cuda.set_device(1)
dev=torch.device("cuda",1)
torch.manual_seed(2846)
def timing(fn):
    for _ in range(8):fn()
    torch.cuda.synchronize(dev);t=time.perf_counter()
    for _ in range(80):fn()
    torch.cuda.synchronize(dev);return 1000*(time.perf_counter()-t)/80
with torch.inference_mode():
    for t in (1,3,4,5,6):
        n=65728
        q=torch.randn(t*4,128,device=dev,dtype=torch.bfloat16)
        k=torch.randn(n,128,device=dev,dtype=torch.bfloat16)
        kf=k.float()
        def ref(a):return a.float()@kf.T
        def candidate(a):
            out=torch.empty((a.shape[0],n),device=dev,dtype=torch.float32)
            kunlun_ops.matmul(a,k,out,w_trans=True)
            return out
        fr=Graph(ref,(q,));fc=Graph(candidate,(q,))
        a=fr(-q);b=fc(-q)
        def selected(mat):return mat.reshape(t,4,-1).relu().sum(1).topk(512).indices.sort(-1).values
        print("scores",t,(a-b).abs().max().item(),torch.equal(selected(a),selected(b)),timing(lambda:fr(q)),timing(lambda:fc(q)),flush=True)
    for t in (1,4,16,256):
        logits=(2*torch.randn(t,256,device=dev)).bfloat16()
        def ref(x):
            values,ids=x.softmax(-1,dtype=torch.float32).topk(8)
            return (values/values.sum(-1,keepdim=True)).bfloat16(),ids
        def native(x):
            weights=torch.empty((t,8),device=dev,dtype=torch.float32)
            ids=torch.empty((t,8),device=dev,dtype=torch.int32)
            kunlun_ops.moe_softmax_topk_norm(x.float(),weights,ids,None,True)
            return weights.bfloat16(),ids
        a,ia=ref(logits);b,ib=native(logits)
        av=torch.zeros_like(logits).scatter_(-1,ia,a)
        bv=torch.zeros_like(logits).scatter_(-1,ib.long(),b)
        print("router",t,torch.equal(av,bv),(av!=bv).sum().item(),timing(lambda:ref(logits)),timing(lambda:native(logits)),flush=True)
