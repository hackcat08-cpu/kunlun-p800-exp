"""Read the last committed GDN state in its native orientation throughout verification."""
import torch
from ple_stage import PleCache
def resident(state,source):
    state.resident_transposed=True
    for idx,buffer in state.recurrent.items():
        layer=source.layers[idx]
        current=layer.recurrent_states[0]
        if not current.transpose(-1,-2).is_contiguous():
            # Expose a logical K,V view backed by native contiguous V,K storage.
            layer.recurrent_states[0]=current.transpose(-1,-2).contiguous().transpose(-1,-2)
        buffer.recurrent=layer.recurrent_states[0]
        buffer.conv=layer.conv_states[0]
    state.ple_conv=source.layers[state.ple_idx].conv_states[1]
    state.seed=lambda source:None
    state.update_recurrent_state=lambda value,layer_idx,state_idx=0:value
    def append(value,idx,state_idx=0,conv_kernel_size=None):
        if state_idx:return PleCache.update_conv_state(state,value,idx,state_idx,conv_kernel_size)
        # Only the accepted prefix can change committed states. The commit graph uses this trail.
        combined=torch.cat((state.recurrent[idx].conv,value),dim=-1)
        state.conv_trail[idx]=combined
        return combined
    state.update_conv_state=append
