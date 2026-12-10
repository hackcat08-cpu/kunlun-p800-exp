"""Graph-captured full-context QSA for verified MTP blocks on one unpadded sequence."""
from copy import copy
import os
import kunlun_ops
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
from qwen4_xpu_fast import Graph,RecurrentBuffers
from qwen4_xpu_verify import VerifyCache, VerifyStage, Verifier, trace
from qwen4_xpu_long import gathered_attention
from long_index import project,pool,select,group_scores

class LongVerifyCache(VerifyCache):
    def __init__(self,layers,source,shared=None,phase=None):
        self.phase=phase
        self.length_tables={}
        self.rotate_pages=os.getenv("QSA_ROTATE_PAGES","1")=="1"
        self.shared={} if shared is None else shared
        self.recurrent={}
        self.attention={}
        self.windows={}
        self.fp32_keys={}
        self.conv_trail={}
        self.recurrent_trail={}
        for idx,layer in layers:
            state=source.layers[idx]
            if hasattr(layer,"self_attn"):
                self.attention[idx]=state
                if idx not in self.shared:
                    def pages(tensor):
                        b,h,n,d=tensor.shape
                        if n%4:
                            tensor=torch.nn.functional.pad(tensor,(0,0,0,4-n%4))
                        return tensor[0].unflatten(1,(-1,4)).transpose(0,1).contiguous()
                    self.shared[idx]=((state.compressed_states["indexer"] if os.getenv("TP_BF16_QSA","0")=="1" else state.compressed_states["indexer"].float()),
                                      pages(state.keys) if phase is not None else None,
                                      pages(state.values) if phase is not None else None)
                self.fp32_keys[idx]=self.shared[idx][0]
            else:
                self.recurrent[idx]=RecurrentBuffers(torch.empty_like(state.conv_states[0]),
                                                      torch.empty_like(state.recurrent_states[0]))
    def seed(self,source):
        for idx,buf in self.recurrent.items():
            state=source.layers[idx]
            if buf.conv is not state.conv_states[0]:
                buf.conv.copy_(state.conv_states[0])
                buf.recurrent.copy_(state.recurrent_states[0])
    def bind(self,source,length):
        for idx,buf in self.recurrent.items():
            state=source.layers[idx]
            state.conv_states[0]=buf.conv
            state.recurrent_states[0]=buf.recurrent
            state.cumulative_length_linear.fill_(length)
        for idx,state in self.attention.items():
            group,window=self.windows[idx]
            chunk=(length//group)-(self.offset//group)
            tail=window[:,chunk]
            rejected=torch.arange(group,device=tail.device)>=length%group
            state.compression_tails["indexer"].copy_(tail.masked_fill(rejected[None,:,None],0))
            state.cumulative_length.fill_(length)

    def attend(self,layer,hidden,pos_emb):
        idx=layer.layer_idx
        state=self.attention[idx]
        slots=self.index
        b,t,_=hidden.shape
        shape=(b,t,-1,layer.head_dim)
        q,gate=layer.q_proj(hidden).view(b,t,-1,2*layer.head_dim).chunk(2,dim=-1)
        q=layer.q_norm(q).transpose(1,2)
        k=layer.k_norm(layer.k_proj(hidden).view(shape)).transpose(1,2)
        v=layer.v_proj(hidden).view(shape).transpose(1,2)
        q,k=q4.apply_rotary_pos_emb(q,k,*pos_emb)
        state.keys.index_copy_(2,slots,k)
        state.values.index_copy_(2,slots,v)
        indexer=layer.indexer
        group=indexer.compress_ratio
        query,raw=project(indexer,hidden,pos_emb)
        initial=state.compression_tails["indexer"]
        num_groups=(t+group-1)//group
        window=torch.nn.functional.pad(initial,(0,0,0,group*num_groups))
        group0=slots[0]//group
        window.index_copy_(1,slots-group0*group,raw)
        window=window.unflatten(1,(-1,group))
        self.windows[idx]=(group,window)
        pooled=pool(indexer,window[:,:-1],pos_emb[0].shape[-1])
        indices=group0+torch.arange(num_groups,device=slots.device)
        compressed=state.compressed_states["indexer"]
        compressed.index_copy_(1,indices,pooled)
        mirror=self.fp32_keys[idx]
        if mirror.data_ptr()!=compressed.data_ptr():mirror.index_copy_(1,indices,pooled.float())
        if self.phase is None:
            selected=select(indexer,query,mirror,slots)
            output=gathered_attention(layer,q,state.keys,state.values,selected)
        else:
            _,key_pages,value_pages=self.shared[idx]
            page,within=slots//group,slots%group
            key_pages[page,:,within,:]=k[0].transpose(0,1)
            value_pages[page,:,within,:]=v[0].transpose(0,1)
            scores,complete,_=group_scores(indexer,query,mirror,slots)
            chosen=scores.topk(indexer.token_budget//group,dim=-1).indices
            pages=torch.cat((chosen,complete),dim=1).int().contiguous()
            native_q=q[0].transpose(0,1).contiguous()
            if self.rotate_pages:
                padded=(t+group-1)//group*group
                order=(torch.arange(padded,device=slots.device)-slots[0]%group)%padded
                inverse=(torch.arange(t,device=slots.device)+slots[0]%group)%padded
                if padded>t:
                    native_q=torch.nn.functional.pad(native_q,(0,0,0,0,0,padded-t))
                    pages=torch.nn.functional.pad(pages,(0,0,0,padded-t))
                native_q=native_q.index_select(0,order)
                pages=pages.index_select(0,order)
                if padded not in self.length_tables:
                    lens=indexer.token_budget+(torch.arange(padded,dtype=torch.int32)+1)%group
                    self.length_tables[padded]=(lens,lens.to(slots.device))
                lens_cpu,lens_device=self.length_tables[padded]
            else:
                if t not in self.length_tables:
                    self.length_tables[t]=indexer.token_budget+(torch.arange(t,dtype=torch.int32)+self.phase+1)%group
                lens_cpu=self.length_tables[t]
                lens_device=(indexer.token_budget+(slots+1)%group).int()
            result=torch.empty_like(native_q)
            kunlun_ops.decode_paged_attention(native_q,key_pages,value_pages,lens_cpu,lens_device,
                                              pages,result,alpha=layer.scaling)
            if self.rotate_pages: result=result.index_select(0,inverse)
            output=result.reshape(1,t,-1)
        return layer.o_proj(output*gate.reshape(b,t,-1).sigmoid()),None

class LongStage(VerifyStage):
    def run(self,hidden,pos,source,offset):
        torch.cuda.set_device(self.device)
        width=hidden.shape[1]
        slots=torch.arange(offset,offset+width,device=self.device)
        args=(hidden.to(self.device),*(value.to(self.device) for value in pos),slots)
        phase=(0 if os.getenv("QSA_ROTATE_PAGES","1")=="1" else offset%4) if getattr(self,"use_pages",False) else None
        graph_key=(width,phase)
        if graph_key not in self.graphs:
            if not hasattr(self,"shared"): self.shared={}
            state=LongVerifyCache(self.layers,source,self.shared,phase)
            state.seed(source)
            def body(x,cos,sin,index):
                if getattr(self,"graph_commit",False): state.seed(source)
                flag=trace.set(state)
                state.index=index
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

def enable(model):
    spec=copy(model.speculative)
    if os.getenv("QSA_LONG_DEPTH"):
        depth=int(os.environ["QSA_LONG_DEPTH"])
        if not hasattr(model,"_long_drafter"):
            draft=copy(spec.drafter)
            draft.depth=depth
            draft.graphs={}
            draft.seed_graphs={}
            model._long_drafter=draft
        spec.drafter=model._long_drafter
        spec.depth=depth
    spec.verifier=copy(spec.verifier)
    spec.verifier.stages=[
        (device, stage if ple else LongStage(stage.layers,device), ple)
        for device,stage,ple in model.speculative.verifier.stages
    ]
    for layer in model.model.language_model.layers:
        if not hasattr(layer,"self_attn"): continue
        attn=layer.self_attn
        if getattr(attn,"_long_verifier_installed",False): continue
        orig=attn.forward
        def forward(hidden_states,position_embeddings,attention_mask=None,cache=None,_layer=attn,_orig=orig,**kw):
            if isinstance(cache,LongVerifyCache): return cache.attend(_layer,hidden_states,position_embeddings)
            return _orig(hidden_states,position_embeddings,attention_mask=attention_mask,cache=cache,**kw)
        attn.forward=forward
        attn._long_verifier_installed=True
    return spec
