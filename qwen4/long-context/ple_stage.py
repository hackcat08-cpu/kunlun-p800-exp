"""Compute the exact n-gram lookups on the CPU and capture the rest of PLE with its decoder stage."""
from itertools import groupby
import os
from time import perf_counter
import torch
from long_verifier import LongStage,LongVerifyCache
from qwen4_xpu_fast import Graph
from qwen4_xpu_verify import trace

class PleCache(LongVerifyCache):
    def __init__(self,layers,source,shared=None,phase=None):
        super().__init__(layers,source,shared,phase)
        self.ple_idx=next(idx for idx,layer in layers if layer.ple is not None)
        self.ple_conv=source.layers[self.ple_idx].conv_states[1].clone()
    def seed(self,source):
        super().seed(source)
        self.ple_conv.copy_(source.layers[self.ple_idx].conv_states[1])
    def update_conv_state(self,value,layer_idx,state_idx=0,conv_kernel_size=None):
        if state_idx==0: return super().update_conv_state(value,layer_idx,state_idx,conv_kernel_size)
        assert state_idx==1 and layer_idx==self.ple_idx
        self.ple_trail=torch.cat((self.ple_conv,value),dim=-1)
        return self.ple_trail
    def bind(self,source,length):
        super().bind(source,length)
        span=self.ple_conv.shape[-1]; accepted=length-self.offset
        source.layers[self.ple_idx].conv_states[1].copy_(self.ple_trail[...,accepted:accepted+span])

class PleStage(LongStage):
    def run_ple(self,hidden,pos,source,offset,embedding):
        torch.cuda.set_device(self.device)
        width=hidden.shape[1]
        slots=torch.arange(offset,offset+width,device=self.device)
        args=(hidden.to(self.device),*(value.to(self.device) for value in pos),slots,embedding.to(self.device))
        phase=(0 if os.getenv("QSA_ROTATE_PAGES","1")=="1" else offset%4) if getattr(self,"use_pages",False) else None
        graph_key=(width,phase)
        if graph_key not in self.graphs:
            if not hasattr(self,"shared"): self.shared={}
            state=PleCache(self.layers,source,self.shared,phase)
            state.seed(source)
            def body(x,cos,sin,index,emb):
                if getattr(self,"graph_commit",False): state.seed(source)
                flag=trace.set(state)
                state.index=index
                state.lexical=emb
                try:
                    for idx,layer in self.layers:
                        state.current=idx
                        x=layer(x,position_embeddings=(cos,sin),cache=state)
                    return x
                finally: trace.reset(flag)
            self.graphs[graph_key]=Graph(body,args),state
        graph,state=self.graphs[graph_key]
        state.offset=offset
        if not getattr(self,"graph_commit",False): state.seed(source)
        return graph(*args),state

class VerifierWithPLE:
    def __init__(self,original,source):
        self.text=original.text
        self.logits=original.logits
        self.primary=original.primary
        self.stages=[]
        for dev,group in groupby(enumerate(self.text.layers),lambda item:next(item[1].parameters()).device):
            group=list(group)
            has_ple=any(layer.ple is not None for idx,layer in group)
            self.stages.append(PleStage(group,dev) if has_ple else LongStage(group,dev))
        for stage in self.stages:
            stage.use_pages=os.getenv("QSA_PAGES","1")=="1"
            stage.graph_commit=os.getenv("QSA_COMMIT_GRAPH","0")=="1"
        self.ple_idx=next(i for i,l in enumerate(self.text.layers) if l.ple is not None)
        owner=self.text.layers[self.ple_idx].ple.ple_embedding
        self.owner=owner
        self.lookup_device=owner.ngram_embedding.weight.device
        self.lookup_wall=0.0
        self.multipliers=owner.layer_multipliers.to(self.lookup_device)
        self.sizes=owner.ngram_heads_vocab_sizes.to(self.lookup_device)
        self.offsets=owner.ngram_heads_offsets.to(self.lookup_device)
        self.trail=source.layers[self.ple_idx].conv_states[2].to(self.lookup_device).clone()
        if not getattr(owner,"_ple_stage_installed",False):
            previous=owner.forward
            def forward(ids,cache=None,**kwargs):
                if isinstance(cache,PleCache): return cache.lexical
                return previous(ids,cache,**kwargs)
            owner.forward=forward
            owner._ple_stage_installed=True
    def lookup(self,ids):
        owner=self.owner
        history=torch.cat((self.trail,ids),-1)
        self.trial=history
        mixed=history*self.multipliers[0]
        blocks=[]
        for shift in range(1,owner.ngram_size):
            mixed=torch.bitwise_xor(mixed,owner._shift_right_ignore_eos(history,shift)*self.multipliers[shift])
            span=slice((shift-1)*owner.heads_per_ngram,shift*owner.heads_per_ngram)
            blocks.append(mixed[:,-ids.shape[1]:,None]%self.sizes[span]+self.offsets[span])
        return owner.ngram_embedding(torch.cat(blocks,-1)).flatten(-2)
    def run(self,ids,source,offset):
        started=perf_counter()
        emb=self.lookup(ids.to(self.lookup_device))
        self.lookup_wall+=perf_counter()-started
        torch.cuda.set_device(self.primary)
        hidden=self.text.embed_tokens(ids)
        pos=torch.arange(offset,offset+ids.shape[1],device=self.primary).view(1,1,-1).expand(3,1,-1)
        pos=self.text.rotary_emb(hidden,pos)
        hidden=hidden.repeat(1,1,self.text.config.hc_count)
        states=[]
        for stage in self.stages:
            if isinstance(stage,PleStage): hidden,state=stage.run_ple(hidden,pos,source,offset,emb)
            else: hidden,state=stage.run(hidden,pos,source,offset)
            states.append((stage.device,state))
        torch.cuda.set_device(self.primary)
        sample=self.text.hyper_connection_mixer(hidden.to(self.primary))
        select_ids=getattr(self.logits,"_select_ids",None)
        ids=select_ids(sample) if select_ids is not None else self.logits(sample).argmax(-1)
        return ids,hidden,states
    def commit(self,source,states,offset,width,accepted):
        for device,state in states:
            torch.cuda.set_device(device)
            if os.getenv("QSA_COMMIT_GRAPH","0")=="1":
                from graph_commit import commit
                commit(state,source,offset,accepted)
            else:
                if accepted<width: state.restore_batch(accepted)
                state.bind(source,offset+accepted)
        self.trail=self.trial[:,accepted:accepted+self.owner.context_len].clone()
        source.layers[self.ple_idx].conv_states[2].copy_(self.trail)
