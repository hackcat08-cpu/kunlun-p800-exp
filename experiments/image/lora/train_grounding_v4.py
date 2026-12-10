"""Assistant-token-only coordinate LoRA, with a frozen visual encoder."""
import argparse,hashlib,json,pathlib,random,time,traceback
from PIL import Image
from grounding_v4_model import load,inputs_for

def main():
    ap=argparse.ArgumentParser()
    for n in ['model','data','output']:ap.add_argument('--'+n,required=True)
    ap.add_argument('--steps',type=int,default=400);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    out=pathlib.Path(a.output);out.mkdir(exist_ok=False);data=pathlib.Path(a.data)
    rows=[json.loads(v) for v in (data/'train.jsonl').read_text().splitlines()]
    state=dict(status='starting',steps=a.steps,batch_size=2,rank=8,learning_rate=5e-5,
        train_manifest_sha256=hashlib.sha256((data/'train.jsonl').read_bytes()).hexdigest(),started_epoch=time.time())
    (out/'run.json').write_text(json.dumps(state,indent=2))
    try:
        import torch
        from peft import LoraConfig,get_peft_model
        torch.manual_seed(7409);rng=random.Random(7409)
        processor,model=load(a.model)
        names=[n for n,_ in model.named_modules() if n.endswith('q_proj')]
        print(json.dumps(dict(event='module_probe',q_projection_examples=names[:4])),flush=True)
        targets=r'.*language_model.*(q_proj|k_proj|v_proj|o_proj)$'
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=targets))
        assert not any(p.requires_grad for n,p in model.named_parameters() if '.visual.' in n)
        state['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        model.config.use_cache=False;model.train()
        # Frozen visual features are deterministic; disable their dropout as well.
        for name,module in model.named_modules():
            if name.endswith('.visual'):module.eval()
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5,weight_decay=.01)
        indices=[];seen=set()
        for step in range(1,a.steps+1):
            optimizer.zero_grad(set_to_none=True);losses=[];tokens_count=0
            for micro in range(2):
                if not indices:indices=list(range(len(rows)));rng.shuffle(indices)
                idx=indices.pop();seen.add(idx);r=rows[idx]
                path=data/r['reference'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['reference_sha256']
                image=Image.open(path).convert('RGB');answer=json.dumps(r['box'],separators=(',',':'))
                prefix=inputs_for(processor,image,r['instruction'])
                batch=inputs_for(processor,image,r['instruction'],answer)
                prefix_len=prefix['input_ids'].shape[1]
                assert torch.equal(batch['input_ids'][0,:prefix_len],prefix['input_ids'][0]),'Prompt mask mismatch'
                labels=batch['input_ids'].clone();labels[:,:prefix_len]=-100
                assert (labels!=-100).sum()>4
                batch=batch.to('cuda');batch['labels']=labels.to('cuda')
                result=model(**batch,use_cache=False);loss=result.loss
                if not torch.isfinite(loss).item():raise FloatingPointError('Non-finite grounding loss')
                (loss/2).backward();losses.append(loss.detach().float().item());tokens_count+=int((labels!=-100).sum())
                del result,loss,batch,prefix,labels
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            if not torch.isfinite(norm).item():raise FloatingPointError('Non-finite grounding gradient')
            optimizer.step()
            row=dict(step=step,loss=sum(losses)/2,gradient_norm=float(norm),assistant_tokens=tokens_count,
                examples_seen=len(seen),seconds=time.time()-state['started_epoch'])
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if step<=3 or step%25==0:print(json.dumps(row),flush=True)
            if step in [100,200,400] or step==a.steps:
                dest=out/f'checkpoint-{step}';model.save_pretrained(dest,safe_serialization=True)
                h=hashlib.sha256((dest/'adapter_model.safetensors').read_bytes()).hexdigest()
                (dest/'complete.json').write_text(json.dumps(dict(step=step,sha256=h),indent=2))
        state.update(status='completed',examples_seen=len(seen),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        state['elapsed_seconds']=time.time()-state['started_epoch'];(out/'run.json').write_text(json.dumps(state,indent=2)+'\n')
        print(json.dumps(state),flush=True)

if __name__=='__main__':main()
