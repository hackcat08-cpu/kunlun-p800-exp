"""Map Qwen4's single-sequence depthwise causal convolution to Kunlun's fused kernel."""
import torch,kunlun_ops
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
original=q4.causal_conv1d_fn
parameters={}
def fused(x,weight,bias=None,activation=None,dilation=1,**kwargs):
    if x.device.type!="cuda" or x.shape[0]!=1 or x.dtype!=torch.bfloat16 or activation!="silu" or kwargs.get("seq_idx") is not None:
        return original(x,weight,bias,activation=activation,dilation=dilation,**kwargs)
    _,dim,t=x.shape
    width=weight.shape[-1]
    size=max(1,(width-1)*dilation)
    key=x.device,t,dim,size
    if key not in parameters:
        lens=torch.tensor([0,t],dtype=torch.int32)
        row=torch.tensor([0],dtype=torch.int32)
        valid=torch.tensor([0],dtype=torch.int32)
        scratch=x.new_zeros((1,size,dim))
        parameters[key]=(lens,lens.to(x.device),row,row.to(x.device),valid,valid.to(x.device),scratch)
    lens,gpu_lens,row,gpu_row,valid,gpu_valid,scratch=parameters[key]
    data=x[0].transpose(0,1).contiguous()
    out=torch.empty_like(data)
    kunlun_ops.causal_conv1d_fn(data,out,dim,t,weight.contiguous(),width,scratch,1,size,
                                lens,gpu_lens,1,bias,cache_indices_cpu=row,cache_indices_xpu=gpu_row,
                                has_initial_state_cpu=valid,has_initial_state_xpu=gpu_valid,act="SWISH",
                                state_seq_stride=scratch.stride(0),dilation=dilation)
    return out.transpose(0,1)[None]
def install(): q4.causal_conv1d_fn=fused
