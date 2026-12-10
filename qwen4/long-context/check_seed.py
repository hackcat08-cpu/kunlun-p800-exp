def check(draft,tokens,history):
    from draft_kv import install
    import torch
    from qwen4_xpu_fast import short_request
    old,commit=draft.prefill,draft.commit_tail
    # Real embedding+target hidden pairs at a boundary. Check both a full prefix and small accepted blocks.
    tokens=tokens.to(draft.device);history=history.to(draft.device)
    flag=short_request.set(True)
    try:
        for count in (1,3,15,64):
            bucket=256;draft.graphs.pop(bucket,None)
            old(tokens[:,:count],history[:,:count],bucket)
            a=draft.graphs[bucket][1]
            keys=a.keys[:,:,:count].clone();values=a.values[:,:,:count].clone()
            draft.graphs.pop(bucket)
            install(draft)
            draft.prefill(tokens[:,:count],history[:,:count],bucket)
            b=draft.graphs[bucket][1]
            errk=(keys-b.keys[:,:,:count]).abs().max().item();errv=(values-b.values[:,:,:count]).abs().max().item()
            print("draft_kv_check",count,errk,errv,flush=True)
            assert errk==0 and errv==0
            draft.graphs.pop(bucket)
    finally:
        short_request.reset(flag)
