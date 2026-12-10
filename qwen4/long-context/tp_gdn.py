import ctypes
from pathlib import Path
import torch
import torch.nn.functional as F
import kunlun_ops
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from qwen4_xpu_verify import trace
P=ctypes.c_void_p
lib=ctypes.CDLL(str(Path(__file__).parent/"kernel-dev/libqwen4_gdn.so"))
fn=lib.qwen4_gdn_pack_launch
fn.argtypes=[P,P,P,P,ctypes.c_int,P];fn.restype=ctypes.c_int
def pack(x):
    rows=x.shape[1];x=x.contiguous()
    assert x.shape==(1,rows,2048) and x.dtype==torch.bfloat16
    shape=(1,rows,8,128)
    q,k,v=(x.new_empty(shape) for _ in range(3))
    if fn(x.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),rows,torch.cuda.current_stream(x.device).cuda_stream):
        raise RuntimeError("P800 GDN QKV pack failed")
    return q,k,v
def install(model):
    for layer in model.model.language_model.layers:
        m=getattr(layer,"linear_attn",None)
        if m is None or (m.num_k_heads,m.num_v_heads,m.head_k_dim,m.head_v_dim)!=(4,8,128,128):continue
        original=m.forward
        # A is a fixed inference parameter.
        neg=-m.A_log.detach().float().exp()
        def forward(hidden_states,cache=None,attention_mask=None,m=m,neg=neg,orig=original,**kw):
            state=trace.get()
            if state is None or not getattr(state,"resident_transposed",False):
                return orig(hidden_states,cache=cache,attention_mask=attention_mask,**kw)
            value=hidden_states
            idx=m.layer_idx
            x=m.in_proj_qkv(value).transpose(1,2)
            z=m.in_proj_z(value)
            b=m.in_proj_b(value);a=m.in_proj_a(value)
            convolved=q4.causal_conv1d_forward(m.conv1d,x,cache,idx,activation=m.activation)
            q,k,v=pack(convolved.transpose(1,2))
            gate=neg*F.softplus(a.float()+m.dt_bias)
            beta=b.sigmoid()
            initial=cache.get_recurrent_state(idx).transpose(-1,-2)
            output,trail=kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2(q,k,v,gate.contiguous(),beta.contiguous(),
                    128**(-.5),initial,inplace_final_state=False,use_qk_l2norm_in_kernel=True,is_h0_transposed=True)
            state.recurrent_trail[idx]=trail
            normalized=m.norm(output.reshape(-1,128),z.reshape(-1,128))
            return m.out_proj(normalized.view(1,value.shape[1],-1))
        m.forward=forward
