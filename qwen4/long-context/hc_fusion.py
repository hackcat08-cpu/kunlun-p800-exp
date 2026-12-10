import ctypes
import torch
import torch.nn.functional as F
from compiled_qsa import _lib
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
mixop=_lib.qwen4_mix_launch
addop=_lib.qwen4_add_launch
P=ctypes.c_void_p
mixop.argtypes=[P,P,P,ctypes.c_int,P]; mixop.restype=ctypes.c_int
addop.argtypes=[P,P,P,P,ctypes.c_int,P]; addop.restype=ctypes.c_int
def mix(norm,gates):
    norm,gates=norm.contiguous(),gates.contiguous()
    out=norm.new_empty((*norm.shape[:-1],2048))
    with torch.cuda.device(norm.device):
        rc=mixop(norm.data_ptr(),gates.data_ptr(),out.data_ptr(),out.numel()//2048,torch.cuda.current_stream(norm.device).cuda_stream)
    if rc: raise RuntimeError(f"Kunlun HC mix failed: {rc}")
    return out
def add(residual,delta,gain):
    residual,delta,gain=residual.contiguous(),delta.contiguous(),gain.contiguous()
    out=torch.empty_like(residual,memory_format=torch.contiguous_format)
    with torch.cuda.device(residual.device):
        rc=addop(residual.data_ptr(),delta.data_ptr(),gain.data_ptr(),out.data_ptr(),out.numel()//8192,torch.cuda.current_stream(residual.device).cuda_stream)
    if rc: raise RuntimeError(f"Kunlun HC injection failed: {rc}")
    return out
def install(model):
    for module in model.modules():
        if isinstance(module,q4.Qwen4MoeTextGatedResidual):
            if getattr(module,"_xpu_fusion",False): continue
            original=module.forward
            def forward(hidden,m=module,orig=original):
                if hidden.dtype!=torch.bfloat16 or hidden.shape[-1]!=8192 or hidden.numel()>16*8192: return orig(hidden)
                norm=m.hc_norm(hidden)
                gates=m.input_mix_weight_up(F.silu(m.input_mix_weight_down(norm)/m.hc_count))
                merged=mix(norm,gates)
                if m.block_inject_weight is None: return merged
                gain=2*torch.sigmoid(m.block_inject_weight(norm)/m.hc_count)
                return merged,hidden,gain
            module.forward=forward;module._xpu_fusion=True
        elif isinstance(module,q4.Qwen4MoeTextDecoderLayer):
            if getattr(module,"_xpu_inject",False): continue
            original=module.forward
            def decoder(hidden_states,position_embeddings,attention_mask=None,conv_mask=None,cache=None,ple_input_ids=None,m=module,orig=original,**kw):
                if hidden_states.dtype!=torch.bfloat16 or hidden_states.shape[-1]!=8192 or hidden_states.numel()>16*8192:
                    return orig(hidden_states,position_embeddings,attention_mask,conv_mask,cache,ple_input_ids,**kw)
                hidden=hidden_states
                if m.ple is not None: hidden=hidden+m.ple(hidden,ple_input_ids,cache,conv_mask=conv_mask,**kw)
                mixed,residual,gain=m.attn_hyper_connection(hidden)
                if m.layer_type=="linear_attention": delta=m.linear_attn(mixed,cache=cache,attention_mask=conv_mask,**kw)
                else: delta,_=m.self_attn(mixed,position_embeddings,attention_mask=attention_mask,cache=cache,**kw)
                hidden=add(residual,delta,gain)
                mixed,residual,gain=m.mlp_hyper_connection(hidden)
                return add(residual,m.mlp(mixed),gain)
            module.forward=decoder;module._xpu_inject=True
