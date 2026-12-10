import ctypes
import torch
from compiled_qsa import _lib
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
fn=_lib.qwen4_rms_launch
P=ctypes.c_void_p; I=ctypes.c_int
fn.argtypes=[P,P,P,P,I,I,I,ctypes.c_float,I,P]
fn.restype=I
def norm(x,weight,group,eps,gate=None,mode=0):
    x=x.contiguous()
    out=torch.empty_like(x)
    gate=gate.contiguous() if gate is not None else None
    n=x.shape[-1];rows=x.numel()//n
    with torch.cuda.device(x.device):
        rc=fn(x.data_ptr(),weight.data_ptr(),gate.data_ptr() if gate is not None else None,out.data_ptr(),n,group,rows,eps,mode,torch.cuda.current_stream(x.device).cuda_stream)
    if rc:raise RuntimeError(f"Kunlun RMS normalization failed: {rc}")
    return out
def install(model):
    for module in model.modules():
        if getattr(module,"_rms_compiled",False):continue
        if isinstance(module,q4.Qwen4MoeTextRMSNorm):
            w=(1.0+module.weight.detach().float()).contiguous()
            group=module.group_size or w.numel()
            epsilon=module.eps
            orig=module.forward
            def run(x,w=w,g=group,eps=epsilon,base=orig):
                if x.device.type=="cuda" and x.dtype==torch.bfloat16 and x.numel()<=131072 and x.shape[-1]==w.numel():
                    return norm(x,w,g,eps)
                return base(x)
            module.forward=run;module._rms_compiled=True
        elif isinstance(module,q4.Qwen4MoeTextRMSNormGated) and module.activation in ("sigmoid","silu"):
            w=module.weight.detach().float().contiguous()
            epsilon=module.variance_epsilon
            mode=1 if module.activation=="sigmoid" else 2
            orig=module.forward
            def run(x,gate,w=w,eps=epsilon,mode=mode,base=orig):
                if x.device.type=="cuda" and x.dtype==torch.bfloat16 and gate.dtype==x.dtype and x.numel()<=131072 and x.shape[-1]==w.numel():
                    return norm(x,w,w.numel(),eps,gate,mode)
                return base(x,gate)
            module.forward=run;module._rms_compiled=True
