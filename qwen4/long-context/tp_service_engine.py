"""Single-sequence TP prefill and decode. All model computation runs on the four P800s."""
import os
import time
import torch
import torch.distributed as dist
from transformers.cache_utils import StaticCache
import qwen4_xpu_long as long
import paged_prefill
from long_index import eager
from decode_driver import benchmark
from prefix_cache import PrefixCache, PREFILL_CHUNK, CHECKPOINT_STRIDE

class Experts:
    """Share resident BF16/FP16 allocations between prefill and the captured decode graphs."""
    def __init__(self,model):
        self.dual=os.getenv("TP_EXPERT_DUAL","0")=="1"
        if self.dual:
            from qwen4_kunlun_kernels import prepare_fused_moe
            prepare_fused_moe(model.model.language_model)
            return
        self.blocks=[]
        for layer in model.model.language_model.layers:
            block=layer.mlp.experts
            weights=[(param.detach(),param.detach().cpu()) for param in (block.gate_up_proj,block.down_proj)]
            self.blocks.append((block,weights))
        self.decode=False
    def switch(self,decode):
        if self.dual or self.decode==decode:return
        for block,weights in self.blocks:
            if decode:
                for name,(resident,original) in zip(("_fused_gate_up","_fused_down"),weights):
                    target=resident.view(torch.float16)
                    target.copy_(resident.half())
                    setattr(block,name,target)
            else:
                del block._fused_gate_up,block._fused_down
                for resident,original in weights:resident.copy_(original)
        self.decode=decode

class Engine:
    def __init__(self,model,tokenizer,rank,device):
        self.model,self.tok,self.rank,self.device=model,tokenizer,rank,device
        self.experts=Experts(model)
        self.limit=1048576
        self.prefix_cache=PrefixCache(model.config.text_config,int(os.getenv("TP_PREFIX_CACHE_ENTRIES","3")))
        long.install()
        long.sparse_indices=eager
        long.gathered_attention=paged_prefill.attention

    def input(self,messages,count,tools=None):
        packed=self.tok.apply_chat_template(messages,tools=tools,add_generation_prompt=True,tokenize=True,
                      return_dict=True,return_tensors="pt",enable_thinking=False).input_ids
        if packed.shape[-1]+count>self.limit:raise ValueError("Prompt and output exceed 1048576 tokens")
        return packed

    @torch.inference_mode()
    def run(self,ids,limit,temperature,on_tokens=None):
        self.experts.switch(False)
        ids=ids.to(self.device)
        n=ids.shape[-1]
        if self.experts.dual and not temperature and n>1 and n+limit+self.model.speculative.depth<=self.model.config.text_config.indexer_budget:
            from transformers.tokenization_utils_base import BatchEncoding
            from qwen4_xpu_fast import short_request
            inputs=BatchEncoding({"input_ids":ids,"attention_mask":torch.ones_like(ids)})
            started=time.perf_counter()
            flag=short_request.set(True)
            try:output,stats=self.model.speculative.generate(inputs,limit,on_tokens=on_tokens)
            finally:short_request.reset(flag)
            return {"prompt_tokens":n,"completion_tokens":len(output),"text":self.tok.decode(output,skip_special_tokens=True),
                    "elapsed_s":time.perf_counter()-started,"cached_prompt_tokens":0,"prefill_tokens":n,**stats}
        speculative=n>=4096 and temperature==0 and limit>=8 and limit<=4096 and n<=524288
        depth=self.model.speculative.depth
        cap=((n+limit+depth+255)//256+1)*256
        started=time.perf_counter()
        window=int(os.getenv("DRAFT_WINDOW","512"))
        last_required=max(1,window) if speculative else 1
        entry,reused=self.prefix_cache.take(ids,cap,max_reuse=n-last_required)
        if entry is not None:
            cap=entry.capacity
        warm=getattr(self.model,"_warm_verifier",None)
        if speculative and warm is not None and warm[0]!=(cap,depth):
            del self.model._warm_verifier,warm
            import gc
            gc.collect();torch.cuda.empty_cache()
        cache=entry.cache if entry is not None else StaticCache(config=self.model.config.text_config,max_cache_len=cap)
        eos=self.model.generation_config.eos_token_id
        stops={eos} if isinstance(eos,int) else set(eos or [])
        kept=[]
        def step(tokens,begin):
            end=begin+tokens.shape[-1]
            pos=torch.arange(begin,end+1,device=self.device)
            flag=long.request_end.set(end)
            try:
                return self.model(input_ids=tokens,position_ids=pos[:-1].view(1,1,-1).expand(3,1,-1),
                    attention_mask={"indexed_attention":pos[None],"linear_attention":None},
                    cache=cache,use_cache=True,logits_to_keep=1).logits[:,-1]
            finally:long.request_end.reset(flag)
        state=paged_prefill.active.set({})
        try:
            for begin in range(reused,n,PREFILL_CHUNK):
                end=min(begin+PREFILL_CHUNK,n)
                hook=None
                if speculative and end>n-window:
                    hook=self.model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(lambda _,args:kept.append(args[0]))
                try:logits=step(ids[:,begin:end],begin)
                finally:
                    if hook is not None:hook.remove()
                if entry is not None and end%CHECKPOINT_STRIDE==0:
                    entry.record(end)
                if self.rank==0 and (end%24576==0 or end==n):
                    print("prefill",end,n,round(time.perf_counter()-started,2),"cached",reused,flush=True)
            torch.cuda.synchronize(self.device)
            prefill=time.perf_counter()-started
            if speculative:
                paged_prefill.active.get().clear()
                self.experts.switch(True)
                first=logits.argmax(-1,keepdim=True)
                output,stats=benchmark(self.model,None,cache,torch.cat(kept,dim=1)[:,-window:],first,
                                       ids[:,-window:],n,limit=limit,emit_metrics=False,on_tokens=on_tokens,protect_source=entry is not None)
            else:
                output=[];stamps=[]
                t0=time.perf_counter()
                for idx in range(limit):
                    if temperature:
                        if self.rank==0:token=torch.multinomial(torch.softmax(logits.float()/temperature,dim=-1),1)
                        else:token=torch.empty((1,1),device=self.device,dtype=torch.long)
                        dist.broadcast(token,src=0)
                    else:token=logits.argmax(-1,keepdim=True)
                    item=token.item()
                    output.append(item);stamps.append((len(output),time.perf_counter()-t0))
                    if on_tokens is not None:on_tokens([item])
                    if item in stops or len(output)==limit:break
                    logits=step(token,n+idx)
                stats={"decode_seconds":stamps[-1][1],"round_stamps":stamps}
            if entry is not None:
                self.prefix_cache.publish(entry)
        finally:paged_prefill.active.reset(state)
        return {"prompt_tokens":n,"completion_tokens":len(output),"text":self.tok.decode(output,skip_special_tokens=True),
                "elapsed_s":time.perf_counter()-started,"prefill_s":prefill,"cached_prompt_tokens":reused,"prefill_tokens":n-reused,**stats}
