"""Share an activation and matmul when two projections consume the same decoder state."""
import torch
import torch.nn.functional as F
from qwen4_int8_linear import Int8Projection
from qwen4_xpu_verify import trace
def pair(first,second):
    w1,w2=first.weight,second.weight
    def small_quant(w): return w.numel()>=2000000 and all(n%64==0 for n in w.shape)
    q1,q2=small_quant(w1),small_quant(w2)
    if first.bias is not None or second.bias is not None or q1!=q2: return
    # The target's per-output-row quantization is independent across concatenated projections.
    joined=torch.cat((w1,w2),dim=0).contiguous()
    op=Int8Projection(joined) if q1 else None
    left=w1.shape[0]
    old1,old2=first.forward,second.forward
    pending=[]
    def start(x):
        if trace.get() is None or x.numel()>16*x.shape[-1]:return old1(x)
        both=op(x) if op is not None else F.linear(x,joined)
        a,b=both.split((left,both.shape[-1]-left),dim=-1)
        pending[:]=[(x,b)]
        return a.contiguous()
    def finish(x):
        if pending:
            previous,b=pending.pop()
            if previous is x:return b.contiguous()
        return old2(x)
    first.forward=start;second.forward=finish
def install(model):
    for layer in model.model.language_model.layers:
        if hasattr(layer,"linear_attn"):
            attn=layer.linear_attn
            pair(attn.in_proj_qkv,attn.in_proj_z)
            pair(attn.in_proj_b,attn.in_proj_a)
        elif hasattr(layer,"self_attn"):
            pair(layer.self_attn.k_proj,layer.self_attn.v_proj)
        shared=layer.mlp.shared_expert
        pair(shared.gate_proj,shared.up_proj)
