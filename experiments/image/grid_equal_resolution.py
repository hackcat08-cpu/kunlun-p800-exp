"""Resolution-matched control and repeatability for the 512px grid route."""
import gc, json, pathlib, time
from PIL import Image
from grid_worker import KEEP, GRID, ROLES

ROOT=pathlib.Path(__file__).resolve().parent
OUT=ROOT/'grid-20261110'
SAFE_GRID = (KEEP + 'Make a square 3 by 3 contact sheet of exactly nine photographs of this SAME '
    'complete product. All nine cells must show the entire product, with its exact original parts, '
    'lettering and numbers. Do not create close-ups, exploded views or unseen back sides. '
    'Three equal rows and columns, no gutters, no frames, no text. '
    'Row 1: white studio background; light gray studio background; cream studio background. '
    'Row 2: on a clean light wood desk; on a clean white desk; on a clean gray desk. '
    'Row 3: on a dark wood desk; on a pale stone tabletop; on a gray shelf. '
    'Keep the product clearly visible, with subtle natural changes in photographic framing.')

def main():
    import torch
    from diffusers import Flux2KleinPipeline
    torch.set_num_threads(8)
    pipe=Flux2KleinPipeline.from_pretrained(str(ROOT/'models/flux'),local_files_only=True,torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    embeddings={}
    with torch.inference_mode():
        for kind,prompt in [('grid',GRID),('grid_safe',SAFE_GRID)]+[(k,KEEP+p) for k,p in ROLES]:
            emb,_=pipe.encode_prompt(prompt,device=torch.device('cuda'));embeddings[kind]=emb.detach()
    pipe.text_encoder=None;gc.collect();torch.cuda.empty_cache()
    items=[i for i in json.loads((ROOT/'data/v2-pilot-10/manifest.json').read_text()) if i['number'] in [1,3,4]]
    refs={i['sku']:Image.open(OUT/i['sku']/'reference.png').convert('RGB') for i in items}
    def call(ref,kind,size,seed):
        torch.cuda.synchronize();t=time.perf_counter()
        with torch.inference_mode():im=pipe(image=ref,prompt_embeds=embeddings[kind],height=size,width=size,num_inference_steps=4,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(seed)).images[0]
        torch.cuda.synchronize();assert im.size==(size,size)
        return im,time.perf_counter()-t
    first=refs[items[0]['sku']];call(first,'hero',512,0)
    rows=[]
    for item in items:
        folder=OUT/item['sku']/'separate_512';folder.mkdir(exist_ok=False)
        seconds=[];save=0
        for i,(kind,_) in enumerate(ROLES):
            im,sec=call(refs[item['sku']],kind,512,int(item['source_sha256'][:8],16)+i)
            t=time.perf_counter();im.save(folder/f'{i+1:02d}.png');save+=time.perf_counter()-t;seconds.append(sec)
        row=dict(sku=item['sku'],mode='separate',size=512,generation_seconds=sum(seconds),individual_seconds=seconds,save_split_seconds=save,files=9)
        rows.append(row);print(json.dumps(row),flush=True)
        (OUT/'equal-resolution-summary.json').write_text(json.dumps(rows,indent=2))
    call(first,'grid',1536,0)
    (OUT/'safe-grid-prompt.txt').write_text(SAFE_GRID)
    for item in items:
        im,sec=call(refs[item['sku']],'grid_safe',1536,int(item['source_sha256'][:8],16))
        folder=OUT/item['sku']/'grid_1536_safe';folder.mkdir(exist_ok=False)
        t=time.perf_counter();im.save(folder/'grid.png')
        for y in range(3):
            for x in range(3):im.crop((x*512,y*512,(x+1)*512,(y+1)*512)).save(folder/f'{y*3+x+1:02d}.png')
        row=dict(sku=item['sku'],mode='grid',strategy='safe_prompt',size=1536,generation_seconds=sec,save_split_seconds=time.perf_counter()-t,files=9)
        rows.append(row);print(json.dumps(row),flush=True)
        (OUT/'equal-resolution-summary.json').write_text(json.dumps(rows,indent=2))
    # Two further seeds per SKU expose layout failures hidden by a single result.
    for item in items:
        for repetition in [1,2]:
            seed=int(item['source_sha256'][:8],16)+repetition
            im,sec=call(refs[item['sku']],'grid',1536,seed)
            folder=OUT/item['sku']/f'grid_1536_repeat{repetition}';folder.mkdir(exist_ok=False)
            t=time.perf_counter();im.save(folder/'grid.png')
            for y in range(3):
                for x in range(3):im.crop((x*512,y*512,(x+1)*512,(y+1)*512)).save(folder/f'{y*3+x+1:02d}.png')
            row=dict(sku=item['sku'],mode='grid',strategy='single',size=1536,repetition=repetition,seed=seed,generation_seconds=sec,save_split_seconds=time.perf_counter()-t,files=9)
            rows.append(row);print(json.dumps(row),flush=True)
            (OUT/'equal-resolution-summary.json').write_text(json.dumps(rows,indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
