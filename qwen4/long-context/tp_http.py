import os
import time
import threading
import torch
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI,HTTPException
from openai_chat import ChatRequest,enable_http_errors,response
from tp_service_engine import Engine
MODEL="Qwen4-35B-A3B"

def serve(model,tok,rank,device):
    engine=Engine(model,tok,rank,device)
    from datetime import timedelta
    ctrl=dist.new_group(backend="gloo",timeout=timedelta(days=365))
    def send(ids,count,temp,on_tokens):
        header=torch.tensor([ids.numel(),count],dtype=torch.long,device="cpu")
        temperature=torch.tensor([temp],dtype=torch.float64,device="cpu")
        ids=ids.to(device)
        dist.broadcast(header,0,group=ctrl);dist.broadcast(temperature,0,group=ctrl);dist.broadcast(ids,0)
        return engine.run(ids,count,temp,on_tokens=on_tokens)
    # All workers run the same causal warmup before rank zero starts accepting requests.
    ids=engine.input([{"role":"user","content":"17加25等于多少？只回答数字。"}],12)
    sample=engine.run(ids,12,0)
    if "42" not in sample["text"]:raise RuntimeError("Unexpected startup response: "+sample["text"])
    filename="/out/tp-prefix-rank"+str(rank)+".pt"
    if os.getenv("TP_PREWARM","1")=="1" and os.path.isfile(filename):
        from decode_driver import benchmark
        data=torch.load(filename,weights_only=False)
        del data["full_draft"]
        engine.experts.switch(True)
        benchmark(model,None,data["cache"],data["history"],data["first"],data["tail"],data["length"],limit=64,emit_metrics=False)
        del data
        print("256K decode graphs warmed",rank,flush=True)
    if rank:
        while True:
            header=torch.empty(2,dtype=torch.long)
            temperature=torch.empty(1,dtype=torch.float64)
            dist.broadcast(header,0,group=ctrl);dist.broadcast(temperature,0,group=ctrl)
            length,count=header.tolist()
            ids=torch.empty((1,length),dtype=torch.long,device=device)
            dist.broadcast(ids,0)
            engine.run(ids,count,temperature.item())
    api=FastAPI()
    enable_http_errors(api)
    lock=threading.Lock()
    @api.get("/health")
    def health():return {"status":"ok","tensor_parallel_size":4,"context_length":engine.limit}
    @api.get("/v1/models")
    def models():return {"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"local","context_length":engine.limit}]}
    @api.post("/v1/chat/completions")
    def chat(r:ChatRequest):
        if r.model!=MODEL:raise HTTPException(404,"Unknown model")
        count=r.max_completion_tokens or r.max_tokens or 256
        tools=None if r.tool_choice=="none" else r.tools
        try:ids=engine.input([m.normalized() for m in r.messages],count,tools=tools)
        except (ValueError,TypeError) as exc:raise HTTPException(400,str(exc)) from exc
        def generate(on_tokens):
            with lock,torch.inference_mode(),torch.cuda.device(device):
                return send(ids,count,r.temperature or 0.,on_tokens)
        return response(generate,r,tok,tools,count)
    uvicorn.run(api,host="0.0.0.0",port=8063)
