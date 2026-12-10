"""Teacher-force the official MTP block on every real input pair; verify its proposals with the full model."""
import copy
import torch
import torch.nn.functional as F
from transformers.cache_utils import StaticCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from long_verifier import LongVerifyCache
from long_index import project,pool
from qwen4_xpu_fast import Graph
def allocate(draft,capacity):
    cfg=copy.deepcopy(draft.config)
    cfg.layer_types=["indexed_attention"];cfg.num_hidden_layers=1;cfg.ple_layer_ids=[]
    return StaticCache(config=cfg,max_cache_len=capacity)
def pair_input(draft,ids,history,slots):
    embedded=F.embedding(ids,draft.embedding)
    lexical=draft.model.fc_embedding(draft.model.pre_fc_norm_embedding(embedded))
    multi=draft.model.pre_fc_norm_hidden(history).unflatten(-1,(draft.model.streams,draft.model.width))
    hidden=(draft.model.fc_hidden(multi)+lexical.unsqueeze(-2)).flatten(-2)
    positions=(slots+1).view(1,1,-1).expand(3,1,-1)
    return hidden,draft.rotary(lexical,positions)
def append_prefix(draft,cache,ids,history,begin):
    if ids.shape[1]==0:return
    dev=draft.device;torch.cuda.set_device(dev)
    t=ids.shape[1]
    slots=torch.arange(begin,begin+t,device=dev)
    hidden,pos=pair_input(draft,ids.to(dev),history.to(dev),slots)
    layer=draft.model.layers[0];attn=layer.self_attn
    mixed,_,_=layer.attn_hyper_connection(hidden)
    shape=(1,t,-1,attn.head_dim)
    k=attn.k_norm(attn.k_proj(mixed).view(shape)).transpose(1,2)
    v=attn.v_proj(mixed).view(shape).transpose(1,2)
    k=q4.apply_rotary_pos_emb(k,cos=pos[0],sin=pos[1])
    cache.update(k,v,0)
    indexer=attn.indexer
    _,raw=project(indexer,mixed,pos)
    mask=torch.arange(begin,begin+t+1,device=dev)[None]
    group=indexer.compress_ratio
    groups,tail=q4.prepare_compression_groups(raw,mask,group,cache.get_compression_tail(0))
    pooled=pool(indexer,groups,pos[0].shape[-1])
    state=cache.layers[0]
    if "indexer" not in state.compressed_states:
        state.compressed_states["indexer"]=pooled.new_zeros((1,(state.max_cache_len+group-1)//group,pooled.shape[-1]))
    cache.update_compressed_states(pooled,0,mask,t,group_size=group,tail=tail,groups=groups)

class FullDrafter:
    def __init__(self,draft,cache):
        self.base=draft;self.device=draft.device
        self.state=LongVerifyCache([(0,draft.model.layers[0])],cache,{},0)
        self.tail=cache.layers[0].compression_tails["indexer"]
        self.graph=None;self.commit_graphs={}
        attn=draft.model.layers[0].self_attn
        if not getattr(attn,"_full_draft",False):
            original=attn.forward
            def forward(hidden_states,position_embeddings,attention_mask=None,cache=None,**kw):
                if isinstance(cache,LongVerifyCache):return cache.attend(attn,hidden_states,position_embeddings)
                return original(hidden_states,position_embeddings,attention_mask=attention_mask,cache=cache,**kw)
            attn.forward=forward;attn._full_draft=True
    def prefill(self,*args):pass
    def step(self,ids,history,slots):
        self.state.index=slots
        new=self.base.forward(ids,history,slots,self.state)
        group,window=self.state.windows[0]
        end=slots[-1:]+1
        tail=window.index_select(1,end//group-slots[:1]//group).squeeze(1)
        invalid=torch.arange(group,device=slots.device)>=end%group
        self.tail.copy_(tail.masked_fill(invalid[None,:,None],0))
        return new
    def propose(self,token,history,position,bucket):
        torch.cuda.set_device(self.device)
        start=torch.full((1,),position-1,device=self.device,dtype=torch.long)
        self.previous=self.tail.clone()
        args=(token.to(self.device),history.to(self.device),start,self.previous)
        if self.graph is None:
            def body(current,prev,slot,initial):
                self.tail.copy_(initial)
                ids=[current]
                for i in range(self.base.depth):
                    prev=self.step(current,prev,slot+i)
                    mixed=self.base.model.hyper_connection_mixer(prev)
                    select=getattr(self.base,"_select_draft",None)
                    if select is None:
                        logits=self.base.int8_output(mixed) if self.base.int8_output else F.linear(mixed,self.base.output)
                        current=logits.argmax(-1)
                    else: current=select(mixed)
                    ids.append(current)
                return torch.cat(ids,dim=-1)
            self.graph=Graph(body,args)
        return self.graph(*args)
    def commit_tail(self,ids,hidden,offset,bucket):
        torch.cuda.set_device(self.device)
        width=ids.shape[1]
        slots=torch.arange(offset-1,offset-1+width,device=self.device)
        args=(ids.to(self.device),hidden.to(self.device),slots,self.previous)
        if width not in self.commit_graphs:
            def body(tokens,history,index,initial):
                self.tail.copy_(initial)
                return self.step(tokens,history,index)
            self.commit_graphs[width]=Graph(body,args)
        self.commit_graphs[width](*args)
