"""Exact, row-sharded lookup of the Qwen4 n-gram table on four physical P800s."""
import torch
from torch.nn import functional as F
class ShardedLookup(torch.nn.Module):
    def __init__(self,table,devices):
        super().__init__()
        self.devices=devices
        rows=table.weight.shape[0]
        self.width=table.weight.shape[1]
        self.ranges=[(rows*i//len(devices),rows*(i+1)//len(devices)) for i in range(len(devices))]
        self.parts=torch.nn.ParameterList([
            torch.nn.Parameter(table.weight.detach()[first:last].to(device),requires_grad=False)
            for (first,last),device in zip(self.ranges,devices)
        ])
    @property
    def weight(self):
        # Transformers uses .weight.device here to select the input/output location.
        return self.parts[0]
    def forward(self,indices):
        original=indices.device
        result=None
        for part,device,(begin,end) in zip(self.parts,self.devices,self.ranges):
            with torch.cuda.device(device):
                local=indices.to(device)
                selected=F.embedding((local-begin).clamp(0,end-begin-1),part)
                selected.masked_fill_(((local<begin)|(local>=end)).unsqueeze(-1),0)
                partial=selected.to(original)
            result=partial if result is None else result+partial
        return result

def install(model):
    idx=next(i for i,l in enumerate(model.model.language_model.layers) if l.ple is not None)
    owner=model.model.language_model.layers[idx].ple.ple_embedding
    old=owner.ngram_embedding
    if isinstance(old,ShardedLookup): return old
    devices=[torch.device("cuda",i) for i in range(4)]
    rows,width=old.weight.shape
    table=ShardedLookup(old,devices)
    # Include both sides of every transition between shards in the bit-exact check.
    ids=[0,rows-1]
    for start,end in table.ranges: ids.extend([start,min(start+1,end-1),end-1])
    ids=torch.tensor(ids,device=old.weight.device)
    expected=old(ids).detach().cpu()
    actual=table(ids.to(devices[0])).detach().cpu()
    if not torch.equal(expected,actual): raise RuntimeError("Device n-gram lookup mismatch")
    owner.ngram_embedding=table
    print("Exact n-gram table shards:",[(str(x.device),tuple(x.shape)) for x in table.parts],flush=True)
    return table
