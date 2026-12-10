import ctypes
from pathlib import Path
import torch
import torch.distributed as dist
P=ctypes.c_void_p
lib=ctypes.CDLL(str(Path(__file__).parent/"kernel-dev/libqwen4_moe.so"))
fn=lib.qwen4_merge_launch
fn.argtypes=[P,P,P,P,ctypes.c_int,P]
fn.restype=ctypes.c_int
def combine(packed,shared,gate):
    rows=shared.numel()//2048
    assert packed.shape==(rows,8,2048) and packed.dtype==torch.float16 and packed.is_contiguous()
    out=torch.empty_like(shared)
    shared=shared.contiguous();gate=gate.contiguous()
    rc=fn(packed.data_ptr(),shared.data_ptr(),gate.data_ptr(),out.data_ptr(),rows,torch.cuda.current_stream(out.device).cuda_stream)
    if rc:raise RuntimeError("MoE merge kernel launch failed with "+str(rc))
    return out
def install(model):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
    ops=torch.ops.xspeedgate_ops
    for block in model.modules():
        if not isinstance(block,q4.Qwen4MoeTextSparseMoeBlock):continue
        original=block.forward
        def forward(value,m=block,orig=original):
            exp=m.experts
            if value.shape[-1]!=2048 or value.numel()>16*2048 or value.dtype!=torch.bfloat16 or not hasattr(exp,"_fused_gate_up"):return orig(value)
            x=value.reshape(-1,2048)
            shared=m.shared_expert(x)
            _,scores,ids=m.gate(x)
            ids=ids.int().contiguous()
            indices,lod,_=ops.moe_pre_small(ids,exp.num_experts,False,False,x)
            active=ops.moe_active_expert_balance(ids,exp.num_experts,False)
            packed=ops.fused_moe(x.half(),exp._fused_gate_up,exp._fused_down,scores.half(),lod,indices,active)
            out=combine(packed,shared,m.shared_expert_gate(x)).view_as(value)
            if getattr(m,"_needs_reduce",False):dist.all_reduce(out)
            return out
        block.forward=forward
