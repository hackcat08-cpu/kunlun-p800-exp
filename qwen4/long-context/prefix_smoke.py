from copy import deepcopy
import torch
from transformers import AutoConfig
from prefix_cache import PrefixCache, CHECKPOINT_STRIDE
from transformers.cache_utils import StaticCompressedLayer,LinearAttentionLayer
conf=AutoConfig.from_pretrained("/model",local_files_only=True).text_config
with torch.inference_mode():
    store=PrefixCache(conf)
    tokens=torch.arange(4608).unsqueeze(0)
    entry,count=store.take(tokens,8192,4400)
    assert count==0
    for layer in entry.cache.layers:
        if isinstance(layer,StaticCompressedLayer):
            kv=torch.arange(20,dtype=torch.float32).view(1,1,4,5)
            layer.update(kv,kv)
            layer.compressed_states["indexer"]=torch.zeros(entry.capacity//4,9).unsqueeze(0)
            layer.compression_tails["indexer"]=torch.full((1,4,9),2.)
        elif isinstance(layer,LinearAttentionLayer):
            layer.update_conv_state(torch.arange(20.).view(1,4,5))
            layer.update_recurrent_state(torch.full((1,4,7,8),3.))
        else:
            raise AssertionError(type(layer))
    pos=4*CHECKPOINT_STRIDE
    entry.record(pos)
    store.publish(entry)
    isolated=deepcopy(entry.cache)
    for layer in isolated.layers:
        if isinstance(layer,StaticCompressedLayer):layer.keys.zero_()
        else:layer.recurrent_states[0].zero_()
    for layer in entry.cache.layers:
        if isinstance(layer,StaticCompressedLayer):layer.compression_tails["indexer"].zero_()
        else:layer.recurrent_states[0].zero_()
    revised=tokens.clone()
    revised[0,pos+100]=-1
    resumed,matched=store.take(revised,33000,3900)
    assert resumed is entry and matched==pos and entry.capacity==65536
    for layer in resumed.cache.layers:
        if isinstance(layer,StaticCompressedLayer):
            assert layer.cumulative_length.item()==pos and layer.keys[0,0,3,-1].item()==19
            assert torch.all(layer.compression_tails["indexer"]==2)
        else:
            assert torch.all(layer.recurrent_states[0]==3)
    assert store.take(tokens+10,8192,4000)[1]==0
    print("checkpoint rollback, growth, isolation and prefix miss passed",flush=True)
