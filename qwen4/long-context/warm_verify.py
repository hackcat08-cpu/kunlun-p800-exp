"""Reuse verification graphs while seeding every mutable state from the current request's real prefill."""
import torch
def reset_layer(target,source):
    if hasattr(source,"keys"):
        target.keys.copy_(source.keys)
        target.values.copy_(source.values)
        target.cumulative_length.copy_(source.cumulative_length)
        for name,values in source.compression_tails.items(): target.compression_tails[name].copy_(values)
        for name,values in source.compressed_states.items(): target.compressed_states[name].copy_(values)
    if hasattr(source,"conv_states"):
        target.cumulative_length_linear.copy_(source.cumulative_length_linear)
        for idx,value in source.conv_states.items():
            if value is not None: target.conv_states[idx].copy_(value)
        for idx,value in source.recurrent_states.items():
            if value is not None: target.recurrent_states[idx].copy_(value)

def reusable(model,spec,cache,protect_source=False):
    from ple_stage import VerifierWithPLE
    first=next(layer for layer in cache.layers if hasattr(layer,"keys"))
    key=(first.keys.shape[-2],spec.depth)
    previous=getattr(model,"_warm_verifier",None)
    if previous is None or previous[0]!=key:
        if protect_source:
            from copy import deepcopy
            cache=deepcopy(cache)
        verifier=VerifierWithPLE(spec.verifier,cache)
        model._warm_verifier=(key,cache,verifier)
        return verifier,cache,False
    _,resident,verifier=previous
    for old,fresh in zip(resident.layers,cache.layers):
        device=old.device
        with torch.cuda.device(device): reset_layer(old,fresh)
    for stage in verifier.stages:
        with torch.cuda.device(stage.device):
            for idx,(mirror,keys,values) in getattr(stage,"shared",{}).items():
                src=resident.layers[idx]
                mirror.copy_(src.compressed_states["indexer"])
                if keys is not None:
                    for out,kv in ((keys,src.keys),(values,src.values)):
                        pad=(-kv.shape[-2])%4
                        if pad: kv=torch.nn.functional.pad(kv,(0,0,0,pad))
                        out.copy_(kv[0].unflatten(1,(-1,4)).transpose(0,1))
    verifier.trail=resident.layers[verifier.ple_idx].conv_states[2].to(verifier.lookup_device).clone()
    verifier.lookup_wall=0
    return verifier,resident,True
