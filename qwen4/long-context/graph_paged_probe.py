exec(open("/task/real256k-v1/paged_probe.py").read())
from qwen4_xpu_fast import Graph
def apply(query,chosen,lens_gpu):
    result=torch.empty_like(query)
    kunlun_ops.decode_paged_attention(query,k,v,lens,lens_gpu,chosen,result,alpha=d**-.5)
    return result
graph=Graph(apply,(q,pages,lengths))
a=graph(q,pages,lengths).clone()
chunks=pages.flip(0).contiguous()
b=graph(q,chunks,lengths)
ref=apply(q,chunks,lengths)
torch.cuda.synchronize()
print("graph change",(b-a).abs().max().item(),"mismatch",(b-ref).abs().max().item(),flush=True)
