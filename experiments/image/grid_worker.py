"""One-call nine-panel FLUX benchmark; original crops are never upscaled."""
import gc, hashlib, json, pathlib, time, traceback
import numpy as np
from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / 'grid-20261110'
ROLES = [
 ('hero', 'A centered full-product studio hero photograph, three-quarter view, pure white background.'),
 ('left', 'A full-product photograph from slightly further left, pure white background.'),
 ('right', 'A full-product photograph from slightly further right, pure white background.'),
 ('above', 'A full-product photograph from slightly above, pure white background.'),
 ('detail1', 'A close-up photograph of the main visible surface and its material texture.'),
 ('detail2', 'A close-up photograph of a different visible construction detail.'),
 ('scene1', 'The whole product resting on a clean light gray tabletop in a simple room, no people.'),
 ('scene2', 'The whole product resting on a light wood tabletop in a simple room, no people.'),
 ('hero2', 'A centered full-product studio photograph with soft shadows on a pale gray background.')]
KEEP = ('Use the exact same product from the reference photograph. Preserve its construction, color, '
        'markings, display digits, shape and number of parts. Do not add accessories, new colors, '
        'extra parts, captions or annotations. Do not invent hidden features. ')
GRID = (KEEP + 'Create ONE contact sheet with exactly THREE equal rows and THREE equal columns: '
        'NINE separate square product photographs, one photograph per cell. Each cell fills exactly '
        'one ninth of the canvas. Align all panel boundaries exactly at one third and two thirds '
        'of the width and height. No gutters, frames, labels, captions, or objects crossing cell boundaries. '
        'Read the cells from left to right, top to bottom. ' + ' '.join(
            f'Cell {i+1}: {p}' for i, (_, p) in enumerate(ROLES)))

def event(event_name, **kw):
    row = dict(event=event_name, **kw)
    print(json.dumps(row), flush=True)
    with (OUT / 'events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')

def main():
    import torch
    import torchvision.ops
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation
    from diffusers import Flux2KleinPipeline
    OUT.mkdir(exist_ok=False)
    (OUT/'worker.py').write_bytes(pathlib.Path(__file__).read_bytes())
    (OUT/'protocol.json').write_text(json.dumps(dict(roles=ROLES, grid_prompt=GRID,
        checkpoint=json.loads((ROOT/'model-lock.json').read_text()), dtype='bfloat16', steps=4,
        crop_policy='integer partition, native pixels, no resizing; whole canvas roundtrip verified',
        timing='warmup excluded; generation and PNG/splitting separate; common prep reported',
        acceptance='candidate outputs only; no automatic merchant acceptance'), indent=2))
    torch.set_num_threads(8)
    items=json.loads((ROOT/'data/v2-pilot-10/manifest.json').read_text())
    items=[i for i in items if i['number'] in [1,3,4]]
    native=torchvision.ops.deform_conv2d
    def deform(input,offset,weight,bias=None,stride=(1,1),padding=(0,0),dilation=(1,1),mask=None):
        return native(input.float(),offset.float(),weight.float(),None if bias is None else bias.float(),stride,padding,dilation,None if mask is None else mask.float()).to(input.dtype)
    torchvision.ops.deform_conv2d=deform
    t=time.perf_counter()
    bg=AutoModelForImageSegmentation.from_pretrained(str(ROOT/'models/bg'),local_files_only=True,trust_remote_code=True).eval().to('cuda').half()
    tr=transforms.Compose([transforms.Resize((1024,1024)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    refs={}
    for item in items:
        start=time.perf_counter();folder=OUT/item['sku'];folder.mkdir()
        p=ROOT/'data/v2-pilot-10'/item['source_file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['source_sha256']
        im=ImageOps.exif_transpose(Image.open(p)).convert('RGB');im.save(folder/'source.png')
        f=item['roi_fraction'];im=im.crop((int(f[0]*im.width),int(f[1]*im.height),int(f[2]*im.width),int(f[3]*im.height)))
        with torch.inference_mode():mask=bg(tr(im).unsqueeze(0).to('cuda').half())[-1].sigmoid()[0].squeeze().float().cpu()
        alpha=transforms.ToPILImage()(mask).resize(im.size,Image.Resampling.LANCZOS)
        box=alpha.point(lambda x:255 if x>32 else 0).getbbox()
        if box is None:raise ValueError('No foreground')
        im=im.crop(box);alpha=alpha.crop(box);scale=min(850/im.width,850/im.height)
        size=(max(1,round(im.width*scale)),max(1,round(im.height*scale)))
        ref=Image.new('RGB',(1024,1024),'white');ref.paste(im.resize(size,Image.Resampling.LANCZOS),((1024-size[0])//2,(1024-size[1])//2),alpha.resize(size,Image.Resampling.LANCZOS))
        ref.save(folder/'reference.png');refs[item['sku']]=ref
        event('reference',sku=item['sku'],seconds=time.perf_counter()-start)
    del bg;gc.collect();torch.cuda.empty_cache();event('preprocess_ready',seconds=time.perf_counter()-t)
    t=time.perf_counter()
    pipe=Flux2KleinPipeline.from_pretrained(str(ROOT/'models/flux'),local_files_only=True,torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True);torch.cuda.synchronize();event('loaded',seconds=time.perf_counter()-t)
    embeddings={}
    with torch.inference_mode():
        for kind,prompt in [('grid',GRID)]+[(k,KEEP+p) for k,p in ROLES]:
            t=time.perf_counter();emb,_=pipe.encode_prompt(prompt,device=torch.device('cuda'))
            embeddings[kind]=emb.detach();torch.cuda.synchronize();event('prompt',kind=kind,seconds=time.perf_counter()-t)
    pipe.text_encoder=None;gc.collect();torch.cuda.empty_cache()
    first=refs[items[0]['sku']]
    def generate(ref,kind,size,seed):
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
        with torch.inference_mode():im=pipe(image=ref,prompt_embeds=embeddings[kind],height=size,width=size,num_inference_steps=4,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(seed)).images[0]
        torch.cuda.synchronize();seconds=time.perf_counter()-t
        assert im.size==(size,size),im.size
        assert np.asarray(im).std()>2,'Blank or nearly blank image'
        return im,seconds,torch.cuda.max_memory_allocated()/1024**3
    rows=[]
    for size in [1024,1536,2048,3072]:
        try:
            _,warm,mem=generate(first,'grid',size,100)
            event('warmup',size=size,seconds=warm,peak_gib=mem)
            selected=items if size!=3072 else items[:1]
            for item in selected:
                sku=item['sku'];ref=refs[sku];seed=int(item['source_sha256'][:8],16)
                for strategy in (['single','board'] if size==1536 else ['single']):
                    inref=ref
                    if strategy=='board':
                        inref=Image.new('RGB',(1536,1536),'white')
                        tile=ref.resize((512,512),Image.Resampling.LANCZOS)
                        for y in range(3):
                            for x in range(3):inref.paste(tile,(x*512,y*512))
                        inref.save(OUT/sku/'board_reference.png')
                    folder=OUT/sku/f'grid_{size}_{strategy}';folder.mkdir()
                    im,sec,mem=generate(inref,'grid',size,seed)
                    t=time.perf_counter();im.save(folder/'grid.png')
                    rebuilt=Image.new('RGB',im.size);dims=[]
                    for y in range(3):
                        for x in range(3):
                            box=(x*size//3,y*size//3,(x+1)*size//3,(y+1)*size//3)
                            tile=im.crop(box);tile.save(folder/f'{y*3+x+1:02d}.png');dims.append(tile.size)
                            rebuilt.paste(tile,box[:2])
                    assert np.array_equal(np.asarray(rebuilt),np.asarray(im))
                    row=dict(sku=sku,mode='grid',strategy=strategy,size=size,generation_seconds=sec,save_split_seconds=time.perf_counter()-t,peak_gib=mem,crop_dimensions=dims,files=9,roundtrip_pixels=True)
                    rows.append(row);event('result',**row)
        except Exception as e:
            event('failed',size=size,error=type(e).__name__+': '+str(e)[:400]);traceback.print_exc();gc.collect();torch.cuda.empty_cache()
        (OUT/'summary.json').write_text(json.dumps(rows,indent=2))
        if size==1024:
            for item in items:
                sku=item['sku'];folder=OUT/sku/'separate_1024';folder.mkdir();seconds=[];save=0;peak=0
                for i,(kind,_) in enumerate(ROLES):
                    im,sec,mem=generate(refs[sku],kind,1024,int(item['source_sha256'][:8],16)+i)
                    t=time.perf_counter();im.save(folder/f'{i+1:02d}.png');save+=time.perf_counter()-t;seconds.append(sec);peak=max(peak,mem)
                row=dict(sku=sku,mode='separate',size=1024,generation_seconds=sum(seconds),individual_seconds=seconds,save_split_seconds=save,peak_gib=peak,files=9)
                rows.append(row);event('result',**row)
            (OUT/'summary.json').write_text(json.dumps(rows,indent=2))
    event('complete',results=len(rows))

if __name__=='__main__':main()
