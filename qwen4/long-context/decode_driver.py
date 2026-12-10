import json, time, os
from pathlib import Path
import torch
from qwen4_xpu_fast import short_request
import long_index
if not hasattr(long_index,"group_scores"):
    from importlib import reload
    reload(long_index)
from long_verifier import enable
def output(**values): print(json.dumps(values,ensure_ascii=False),flush=True)
def synchronize():
    for device in range(4): torch.cuda.synchronize(device)
def benchmark(model,tok,cache,history,first,tail,n,limit=None,emit_metrics=True,full_draft_state=None,on_tokens=None,protect_source=False):
    report=output if emit_metrics else lambda **kwargs: None
    if os.getenv("QSA_DEVICE_PLE","0")=="1":
        from device_ple import install
        install(model)
    spec=enable(model)
    if os.getenv("PLE_GRAPH","1")=="1":
        from ple_stage import VerifierWithPLE
        if os.getenv("QSA_WARM_VERIFY","0")=="1" and os.getenv("QSA_COMMIT_GRAPH","0")=="1":
            from warm_verify import reusable
            spec.verifier,cache,reused=reusable(model,spec,cache,protect_source=protect_source)
            report(event="graph_reuse",reused=reused)
        else: spec.verifier=VerifierWithPLE(spec.verifier,cache)
    first=first.to(spec.verifier.primary)
    draft=spec.drafter
    window=min(tail.shape[1],int(os.getenv('DRAFT_WINDOW','128')))
    tail=tail[:,-window:]
    history=history[:,-window:]
    context=tail.shape[1]
    if full_draft_state is not None:
        from true_draft import FullDrafter
        draft=FullDrafter(draft,full_draft_state)
        context=n
    limit=limit or int(os.getenv("DECODE_LIMIT","256"))
    bucket=1 << (context+limit+spec.depth).bit_length()
    history=history.to(draft.device)
    base_hidden=history[:,-1:]
    flag=short_request.set(True)
    try: draft.prefill(tail[:,1:],history[:,:-1],bucket)
    finally: short_request.reset(flag)
    commit_stream=torch.cuda.Stream(device=spec.verifier.primary) if os.getenv("TP_OVERLAP_COMMIT","0")=="1" else None
    emitted=[]; stamps=[]; accepted=[]; tick=time.perf_counter
    report(event="decode_config",depth=spec.depth,draft_window=window,ple_graph=os.getenv("PLE_GRAPH","1"))
    eos=model.generation_config.eos_token_id
    stops={eos} if isinstance(eos,int) else set(eos or [])
    synchronize()
    start=tick()
    while len(emitted)<limit:
        offset=n+len(emitted)
        relative=context+len(emitted)
        flag=short_request.set(True)
        try: trial=draft.propose(first,base_hidden,relative,bucket)
        finally: short_request.reset(flag)
        if commit_stream is not None:torch.cuda.current_stream(spec.verifier.primary).wait_stream(commit_stream)
        pred,hidden,state=spec.verifier.run(trial.to(spec.verifier.primary),cache,offset)
        target=pred[0].tolist()
        values=trial[0].tolist()
        count=1
        while count<len(values) and target[count-1]==values[count]: count+=1
        accepted.append(count)
        previous_count=len(emitted)
        for item in values[:count]:
            emitted.append(item)
            if len(emitted)==limit or item in stops: break
        if on_tokens is not None:on_tokens(emitted[previous_count:])
        # Both token lists are now materialized on the host.
        stamps.append((len(emitted),tick()-start))
        if len(stamps)==1 or len(stamps)%16==0:
            report(event="decode_progress",tokens=len(emitted),elapsed=stamps[-1][1])
        if len(emitted)==limit or emitted[-1] in stops: break
        if commit_stream is None:
            spec.verifier.commit(cache,state,offset,len(values),count)
        else:
            commit_stream.wait_stream(torch.cuda.current_stream(spec.verifier.primary))
            with torch.cuda.stream(commit_stream):
                spec.verifier.commit(cache,state,offset,len(values),count)
        flag=short_request.set(True)
        try:
            if os.getenv("TP_SKIP_SEED","0")=="1" and full_draft_state is None:
                # First KV was generated from the exact target hidden state at the start of this round.
                if count>1: draft.commit_tail(trial[:,1:count],hidden[:,:count-1],relative+1,bucket)
            else:
                history=torch.cat((base_hidden.to(hidden.device),hidden[:,:count-1]),dim=1)
                draft.commit_tail(trial[:,:count],history,relative,bucket)
        finally: short_request.reset(flag)
        base_hidden=hidden[:,count-1:count]
        first=pred[:,count-1:count]
    end=stamps[-1][1]
    init_count,init_s=stamps[0]
    report(event="decode_result",prompt_tokens=n,completion_tokens=len(emitted),elapsed=end,
           warm_tps=(len(emitted)-init_count)/(end-init_s) if len(stamps)>1 else None,
           full_tps=len(emitted)/end,accepted_by_round=accepted,stamps=stamps,lookup_host_wall_s=getattr(spec.verifier,"lookup_wall",None),
           ids=emitted,text=tok.decode(emitted,skip_special_tokens=True) if emit_metrics else None)
    return emitted,{"rounds":len(stamps),"drafted":len(stamps)*spec.depth,"accepted_drafts":sum(x-1 for x in accepted),"round_stamps":stamps,"decode_seconds":end}
