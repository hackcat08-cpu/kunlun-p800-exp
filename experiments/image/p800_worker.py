"""P800 full workflow timing. Candidates are not commercial acceptance results."""
import argparse, concurrent.futures, gc, hashlib, importlib.metadata, json, pathlib, threading, time, traceback
from PIL import Image, ImageOps
from pilot_v2_worker import facts_card

ROOT=pathlib.Path(__file__).resolve().parent
ANGLES=[('left10','Move the camera slightly to the left, revealing a little of the left side, approximately 10 degrees.'),('right10','Move the camera slightly to the right, revealing a little of the right side, approximately 10 degrees.'),('above10','Move the camera slightly higher to reveal a little more of the top, approximately 10 degrees.'),('left15','Move the camera to the left by approximately 15 degrees, revealing the left side.'),('right15','Move the camera to the right by approximately 15 degrees, revealing the right side.'),('above15','Move the camera higher by approximately 15 degrees to reveal more of the top.'),('left_above','Move the camera a little left and higher, approximately 10 degrees in each direction.'),('right_above','Move the camera a little right and higher, approximately 10 degrees in each direction.'),('right5','Move the camera very slightly to the right by approximately 5 degrees.')]
LOCK=threading.Lock()
START=time.perf_counter()
OUT=None

def event(event_name, **fields):
    row={'event':event_name,'elapsed':time.perf_counter()-START,**fields}
    with LOCK:
        print(json.dumps(row,ensure_ascii=False),flush=True)
        if OUT:
            with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/p800-baseline');p.add_argument('--mode',choices=['smoke','serial','concurrent','batch'],default='smoke');p.add_argument('--slots',type=int,choices=[6,10],default=6);p.add_argument('--groups',type=int,default=4);p.add_argument('--offset',type=int,default=0);p.add_argument('--batch-edits',action='store_true');p.add_argument('--start-gate');p.add_argument('--ready-file');a=p.parse_args()
    OUT=ROOT/a.output;OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'worker.py').write_bytes(pathlib.Path(__file__).read_bytes())
    import torch
    import numpy as np
    from torchvision import transforms
    import torchvision.ops
    # Current P800 torchvision deformable convolution requires FP32 parameters.
    # Keep the rest of BiRefNet in FP16; cast only this operator and its result.
    native_deform=torchvision.ops.deform_conv2d
    def fp32_deform(input,offset,weight,bias=None,stride=(1,1),padding=(0,0),dilation=(1,1),mask=None):
        result=native_deform(input.float(),offset.float(),weight.float(),None if bias is None else bias.float(),stride,padding,dilation,None if mask is None else mask.float())
        return result.to(input.dtype)
    torchvision.ops.deform_conv2d=fp32_deform
    from diffusers import Flux2KleinPipeline
    from transformers import AutoModelForImageSegmentation
    torch.set_num_threads(8)
    items=json.loads((ROOT/'data/v2-pilot-10/manifest.json').read_text())[a.offset:a.offset+a.groups]
    if a.slots==10:
        for item in items:
            item['prompts']={kind:('Photograph the exact same product from a slightly different camera viewpoint. '+change+' Preserve its shape, material, color, logo, markings and number of parts. Keep the whole product visible, centered, on a pure white background. Change the 3D camera viewpoint, do not merely rotate the flat image.') for kind,change in ANGLES}
    env={'packages':{n:importlib.metadata.version(n) for n in ['torch','torchvision','diffusers','transformers','accelerate','Pillow','xmlir']},'gpu':torch.cuda.get_device_name(),'devices':torch.cuda.device_count(),'model_lock':json.loads((ROOT/'model-lock.json').read_text()),'dtype':'bfloat16','matting_dtype':'fp16 with deform_conv2d in fp32','steps':4,'size':1024,'mode':a.mode,'slots':a.slots,'groups':len(items)}
    env['worker_sha256']=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    env['batch_edits']=a.batch_edits or a.mode=='batch'
    (OUT/'environment.json').write_text(json.dumps(env,indent=2))
    event('start',environment=env)
    t=time.perf_counter();pipe=Flux2KleinPipeline.from_pretrained(str(ROOT/'models/flux'),local_files_only=True,torch_dtype=torch.bfloat16).to('cuda');pipe.set_progress_bar_config(disable=True);torch.cuda.synchronize();event('flux_loaded',seconds=time.perf_counter()-t)
    embeddings={};t=time.perf_counter()
    with torch.inference_mode():
        for item in items:
            for kind,prompt in item['prompts'].items():
                before=time.perf_counter(); emb,_=pipe.encode_prompt(prompt,device=torch.device('cuda'));embeddings[item['sku'],kind]=emb.detach();torch.cuda.synchronize();event('prompt_cached',sku=item['sku'],kind=kind,seconds=time.perf_counter()-before)
    pipe.text_encoder=None;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();event('prompts_ready',seconds=time.perf_counter()-t)
    bg=AutoModelForImageSegmentation.from_pretrained(str(ROOT/'models/bg'),local_files_only=True,trust_remote_code=True).eval().to('cuda').half()
    tr=transforms.Compose([transforms.Resize((1024,1024)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def matte(im):
        with torch.inference_mode():mask=bg(tr(im).unsqueeze(0).to('cuda').half())[-1].sigmoid()[0].squeeze().float().cpu()
        return transforms.ToPILImage()(mask).resize(im.size,Image.Resampling.LANCZOS)
    def composite(im,alpha):
        box=alpha.point(lambda x:255 if x>32 else 0).getbbox()
        if box is None:raise ValueError('No foreground')
        im=im.crop(box);alpha=alpha.crop(box);scale=min(850/im.width,850/im.height);size=(max(1,round(im.width*scale)),max(1,round(im.height*scale)));im=im.resize(size,Image.Resampling.LANCZOS);alpha=alpha.resize(size,Image.Resampling.LANCZOS);canvas=Image.new('RGB',(1024,1024),'white');canvas.paste(im,((1024-size[0])//2,(1024-size[1])//2),alpha);return canvas
    def reference(item):
        path=ROOT/'data/v2-pilot-10'/item['source_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['source_sha256'];im=ImageOps.exif_transpose(Image.open(path)).convert('RGB');f=item['roi_fraction'];im=im.crop((int(f[0]*im.width),int(f[1]*im.height),int(f[2]*im.width),int(f[3]*im.height)));return composite(im,matte(im))
    first=reference(items[0]);event('matting_ready')
    def step_callback(p,i,t,k):event('step',step=i);return k
    t=time.perf_counter()
    warm_batch=len(items[0]['prompts']) if env['batch_edits'] else 1
    warm_embedding=embeddings[items[0]['sku'],next(iter(items[0]['prompts']))]
    if warm_batch>1:warm_embedding=torch.cat([warm_embedding]*warm_batch)
    warm_generator=[torch.Generator('cuda').manual_seed(i) for i in range(warm_batch)] if warm_batch>1 else torch.Generator('cuda').manual_seed(0)
    with torch.inference_mode():pipe(image=first,prompt_embeds=warm_embedding,height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=warm_generator,callback_on_step_end=step_callback)
    torch.cuda.synchronize();event('warmup_finished',seconds=time.perf_counter()-t)
    if a.ready_file:(ROOT/a.ready_file).write_text('ready')
    if a.start_gate:
        gate_deadline=time.monotonic()+300
        while not (ROOT/a.start_gate).exists():
            if time.monotonic()>gate_deadline:raise TimeoutError('Start gate not released')
            time.sleep(.02)
    torch.cuda.reset_peak_memory_stats()
    submitted=time.perf_counter()
    def group(index,local_pipe):
        item=items[index];sku=item['sku'];folder=OUT/sku;folder.mkdir();begin=time.perf_counter();event('group_started',sku=sku,queue_seconds=begin-submitted)
        ref=reference(item);ref.save(folder/'01_white.png');records=[]
        kinds=list(item['prompts'])
        seed=int(item['source_sha256'][:8],16)
        batch_seconds=None
        if a.mode=='batch' or a.batch_edits:
            t=time.perf_counter()
            with torch.inference_mode():outputs=local_pipe(image=ref,prompt_embeds=torch.cat([embeddings[sku,k] for k in kinds]),height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(seed+i+2) for i in range(len(kinds))]).images
            torch.cuda.synchronize();batch_seconds=time.perf_counter()-t;event('batch_inference',sku=sku,seconds=batch_seconds,count=len(outputs))
            if len(outputs)!=len(kinds):raise ValueError('Unexpected batch output count')
        else:outputs=None
        for i,kind in enumerate(kinds):
            t=time.perf_counter()
            if outputs is None:
                with torch.inference_mode():result=local_pipe(image=ref,prompt_embeds=embeddings[sku,kind],height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(seed+i+2)).images[0]
                torch.cuda.synchronize()
            else:result=outputs[i]
            inference=time.perf_counter()-t if outputs is None else None
            result.save(folder/f'{i+2:02d}_{kind}_raw.png')
            if kind!='scene':result=composite(result,matte(result))
            arr=np.asarray(result)
            if not np.isfinite(arr).all() or (arr.min(axis=2)<245).mean()<.0001:raise ValueError('Invalid image')
            result.save(folder/f'{i+2:02d}_{kind}.png');records.append({'kind':kind,'inference_seconds':inference,'total_seconds':time.perf_counter()-t});event('image_finished',sku=sku,**records[-1])
        if a.slots==6:
            ref.crop((170,170,854,854)).resize((1024,1024),Image.Resampling.LANCZOS).save(folder/'detail.png')
            font=ROOT/'data/arial.ttf'
            if not font.exists():font=pathlib.Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
            facts_card(ref,item,font).save(folder/'facts.png')
        now=time.perf_counter();r={'sku':sku,'outputs':a.slots,'generated':len(kinds),'service_seconds':now-begin,'latency_seconds':now-submitted,'batch_inference_seconds':batch_seconds,'images':records};event('group_finished',**r);return r
    if a.mode=='concurrent':
        pipes=[]
        for _ in items:
            components=dict(pipe.components);components['scheduler']=type(pipe.scheduler).from_config(pipe.scheduler.config);q=Flux2KleinPipeline(**components);q.set_progress_bar_config(disable=True);pipes.append(q)
        submitted=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:results=list(pool.map(lambda pair:group(*pair),enumerate(pipes)))
    else:results=[group(i,pipe) for i in range(len(items))]
    torch.cuda.synchronize();window=time.perf_counter()-submitted
    summary={'status':'completed','mode':a.mode,'groups':results,'window_seconds':window,'outputs':sum(r['outputs'] for r in results),'generated_outputs':sum(r['generated'] for r in results),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'target_seconds':40,'all_groups_within_40_seconds':all(r['latency_seconds']<=40 for r in results),'latency_scope':'Local submission through complete PNGs including foreground segmentation, edits, post-matting and CPU layout. Excludes cold start, prompt preparation, network, review. Serial queue starts simultaneously; first single group service_seconds is baseline.','quality_status':'technical candidates; no merchant acceptance','environment':env}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));event('completed',summary=summary)

if __name__=='__main__':
    try:main()
    except Exception as e:
        event('failed',error_type=type(e).__name__,message=str(e));traceback.print_exc();raise
