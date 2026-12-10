"""Capture the entire local TP verification shard, including lexical lookup and global token selection."""
import os
import torch
from ple_stage import PleCache, VerifierWithPLE
from qwen4_xpu_fast import Graph
from qwen4_xpu_verify import trace

def install():
    original=VerifierWithPLE.run
    def run(self,ids,source,offset):
        if len(self.stages)!=1 or not hasattr(self.logits,"_select_ids"):
            return original(self,ids,source,offset)
        stage=self.stages[0]
        torch.cuda.set_device(stage.device)
        slots=torch.arange(offset,offset+ids.shape[1],device=stage.device)
        key=("tp",ids.shape[1])
        if key not in stage.graphs:
            if not hasattr(stage,"shared"):stage.shared={}
            state=PleCache(stage.layers,source,stage.shared,0)
            if os.getenv("TP_RESIDENT","0")=="1":
                from tp_resident import resident
                resident(state,source)
            def body(tokens,index):
                state.seed(source)
                # Cache graph inputs are request-specific resident tensors, restored by warm_verify.
                self.trail=source.layers[self.ple_idx].conv_states[2]
                state.index=index
                state.lexical=self.lookup(tokens)
                hidden=self.text.embed_tokens(tokens)
                pos=self.text.rotary_emb(hidden,index.view(1,1,-1).expand(3,1,-1))
                hidden=hidden.repeat(1,1,self.text.config.hc_count)
                flag=trace.set(state)
                try:
                    for idx,layer in stage.layers:
                        state.current=idx
                        hidden=layer(hidden,position_embeddings=pos,cache=state)
                finally:trace.reset(flag)
                return self.logits._select_ids(self.text.hyper_connection_mixer(hidden)),hidden,self.trial
            stage.graphs[key]=Graph(body,(ids,slots)),state
        graph,state=stage.graphs[key]
        state.offset=offset
        pred,hidden,self.trial=graph(ids,slots)
        return pred,hidden,[(stage.device,state)]
    VerifierWithPLE.run=run
