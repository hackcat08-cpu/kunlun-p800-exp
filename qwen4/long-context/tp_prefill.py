import json,time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers.cache_utils import StaticCache
import qwen4_xpu_long as long
import paged_prefill
from long_index import eager
import true_draft
def actual(model,tok,device,rank):
    req=json.loads(Path("/bench/request.json").read_text())
    ids=tok.apply_chat_template(req["messages"],add_generation_prompt=True,tokenize=True,return_dict=True,
                                return_tensors="pt",enable_thinking=False).input_ids.to(device)
    n=ids.shape[1];assert n==262144
    cap=n+768
    cache=StaticCache(config=model.config.text_config,max_cache_len=cap)
    draft=model.speculative.drafter; draft_state=true_draft.allocate(draft,cap)
    long.install()
    long.sparse_indices=eager
    long.gathered_attention=paged_prefill.attention
    ctx=paged_prefill.active.set({})
    saved=[];t0=time.perf_counter()
    for begin in range(0,n,192):
        end=min(n,begin+192); pos=torch.arange(begin,end+1,device=device)
        captured=[]
        hook=model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(lambda _,args:captured.append(args[0]))
        flag=long.request_end.set(end)
        try:
            out=model(input_ids=ids[:,begin:end],position_ids=pos[:-1].view(1,1,-1).expand(3,1,-1),
                      attention_mask={"indexed_attention":pos[None],"linear_attention":None},
                      cache=cache,use_cache=True,logits_to_keep=1)
        finally: long.request_end.reset(flag);hook.remove()
        history=captured[-1]
        next_ids=ids[:,begin+1:min(end+1,n)]
        true_draft.append_prefix(draft,draft_state,next_ids,history[:,:next_ids.shape[1]],begin)
        if end>n-2048:saved.append(history.detach().cpu())
        if end==n or begin==0 or (begin//192)%64==63:
            torch.cuda.synchronize(device)
            if rank==0:print(json.dumps(dict(event="real_tp_prefill",tokens=end,seconds=time.perf_counter()-t0)),flush=True)
    paged_prefill.active.reset(ctx)
    assert torch.isfinite(out.logits).all().item()
    assert draft_state.layers[0].get_seq_length()==n-1
    return dict(cache=cache,history=torch.cat(saved,dim=1)[:,-2048:].contiguous(),
                first=out.logits[:,-1].argmax(-1,keepdim=True).cpu(),tail=ids[:,-2048:].cpu(),
                length=n,full_draft=draft_state)
