"""Nine independent images in one batch, matched 512px control."""
import gc,json,pathlib,time
from PIL import Image
from grid_worker import KEEP,ROLES
ROOT=pathlib.Path(__file__).resolve().parent
OUT=ROOT/'grid-20261110'
def main():
    import torch
    from diffusers import Flux2KleinPipeline
    torch.set_num_threads(8)
    pipe=Flux2KleinPipeline.from_pretrained(str(ROOT/'models/flux'),local_files_only=True,torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    with torch.inference_mode():emb=torch.cat([pipe.encode_prompt(KEEP+p,device=torch.device('cuda'))[0].detach() for k,p in ROLES])
    pipe.text_encoder=None;gc.collect();torch.cuda.empty_cache()
    items=[i for i in json.loads((ROOT/'data/v2-pilot-10/manifest.json').read_text()) if i['number'] in [1,3,4]]
    def call(item,seed):
        ref=Image.open(OUT/item['sku']/'reference.png').convert('RGB')
        torch.cuda.synchronize();t=time.perf_counter()
        with torch.inference_mode():ims=pipe(image=ref,prompt_embeds=emb,height=512,width=512,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(seed+i) for i in range(9)]).images
        torch.cuda.synchronize();assert len(ims)==9 and all(im.size==(512,512) for im in ims)
        return ims,time.perf_counter()-t
    call(items[0],0);rows=[]
    for item in items:
        ims,sec=call(item,int(item['source_sha256'][:8],16))
        folder=OUT/item['sku']/'batch_512';folder.mkdir(exist_ok=False);t=time.perf_counter()
        for i,im in enumerate(ims):im.save(folder/f'{i+1:02d}.png')
        row=dict(sku=item['sku'],mode='batch',size=512,generation_seconds=sec,save_split_seconds=time.perf_counter()-t,files=9)
        rows.append(row);print(json.dumps(row),flush=True)
        (OUT/'batch-control-summary.json').write_text(json.dumps(rows,indent=2))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
