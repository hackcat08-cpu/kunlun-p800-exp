"""Commit a verified proposal prefix without replacing the request's recurrent-state tensors."""
import torch
from qwen4_xpu_fast import Graph
def commit(state,source,offset,count):
    dev=state.index.device
    args=(torch.tensor([count],device=dev),torch.tensor([offset],device=dev))
    if not hasattr(state,"commit_graph"):
        def apply(accepted,begin):
            length=begin+accepted
            for idx,buf in state.recurrent.items():
                target=source.layers[idx]
                target.recurrent_states[0].copy_(state.recurrent_trail[idx].index_select(0,accepted-1).transpose(-1,-2))
                keep=buf.conv.shape[-1]
                slots=torch.arange(keep,device=dev)+accepted
                target.conv_states[0].copy_(state.conv_trail[idx].index_select(-1,slots))
                target.cumulative_length_linear.copy_(length[0])
            for idx,target in state.attention.items():
                group,window=state.windows[idx]
                chunk=(length//group)-(begin//group)
                tail=window.index_select(1,chunk).squeeze(1)
                rejected=torch.arange(group,device=dev)>=length%group
                target.compression_tails["indexer"].copy_(tail.masked_fill(rejected[None,:,None],0))
                target.cumulative_length.copy_(length[0])
            if hasattr(state,"ple_conv"):
                keep=state.ple_conv.shape[-1]
                slots=torch.arange(keep,device=dev)+accepted
                source.layers[state.ple_idx].conv_states[1].copy_(state.ple_trail.index_select(-1,slots))
            return length
        state.commit_graph=Graph(apply,args)
    state.commit_graph(*args)
