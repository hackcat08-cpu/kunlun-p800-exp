from types import SimpleNamespace
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from long_index import select
torch.set_num_threads(4)
torch.manual_seed(20261206)
for offset in (0,1,2,3,2047,4096,4099,262144):
    for width in (1,5,6,7,16):
        n=(offset+width+3)//4
        q=torch.randn(1,width,4,128)
        keys=torch.randn(1,n,128)
        slots=torch.arange(offset,offset+width)
        scores=(q @ keys.transpose(-1,-2).unsqueeze(1)).relu().sum(-2)/(128**.5)
        mask=(torch.arange(-offset-width-768,1)+offset+width)[None]
        old=q4.select_compression_indices(scores,mask,2048,4)
        new=select(SimpleNamespace(compress_ratio=4,token_budget=2048),q,keys,slots)
        for a,b in zip(old[0],new[0]):
            a=a[a>=0].sort().values; b=b[b>=0].sort().values
            if not torch.equal(a,b):
                delta=len(set(a.tolist()).symmetric_difference(b.tolist()))
                raise AssertionError((offset,width,delta,a[:5],b[:5]))
print("40 length/width combinations matched the reference sets.")
