import json,os
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from transformers import AutoTokenizer,Qwen4MoeForConditionalGeneration
from qwen4_kunlun_kernels import install,prepare_fused_moe
from qwen4_xpu_fast import install as install_fast
from qwen4_xpu_mtp import Speculative
import qwen4_xpu_tp as tp
import decode_driver
from ple_stage import VerifierWithPLE
os.environ.setdefault("TP_BF16_QSA","1")
rank=int(os.environ["LOCAL_RANK"])
device=torch.device("cuda",rank)
torch.cuda.set_device(device)
torch.set_num_threads(4)
torch.set_float32_matmul_precision("highest")
dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=4))
path=Path("/model")
install(use_experts=True)
tok=AutoTokenizer.from_pretrained(path/"tokenizer-compat",local_files_only=True,trust_remote_code=False)
model,info=Qwen4MoeForConditionalGeneration.from_pretrained(path,local_files_only=True,use_safetensors=True,dtype=torch.bfloat16,attn_implementation="eager",experts_implementation="eager",use_kernels=False,output_loading_info=True)
assert not info["missing_keys"] and not info["mismatched_keys"]
class RankLookup(torch.nn.Module):
    def __init__(self,table):
        super().__init__()
        n=table.weight.shape[0]
        self.start=n*rank//4; self.stop=n*(rank+1)//4
        self.weight=torch.nn.Parameter(table.weight.detach()[self.start:self.stop].to(device),requires_grad=False)
    def forward(self,ids):
        result=torch.nn.functional.embedding((ids-self.start).clamp(0,self.stop-self.start-1),self.weight)
        result.masked_fill_(((ids<self.start)|(ids>=self.stop))[...,None],0)
        dist.all_reduce(result)
        return result
def move(x):
    if torch.is_tensor(x): return x.to(device)
    if isinstance(x,dict):
        for k in list(x): x[k]=move(x[k])
    if isinstance(x,list): return [move(v) for v in x]
    return x
def load_state():
    filename=Path("/out/tp-prefix-rank"+str(rank)+".pt")
    if os.getenv("TP_NATIVE_PREFIX","1")=="1" and filename.is_file():
        data=torch.load(filename,weights_only=False)
        data.pop("full_draft",None)
        return data
    data=torch.load("/bench/prefix.pt",map_location="cpu",weights_only=False)
    for layer in data["cache"].layers:
        if hasattr(layer,"keys"):
            kv=rank//2
            layer.keys=layer.keys[:,kv:kv+1].contiguous()
            layer.values=layer.values[:,kv:kv+1].contiguous()
            layer.num_heads=1
        if hasattr(layer,"conv_states"):
            conv=layer.conv_states[0]
            groups=conv.split((2048,2048,4096),dim=1)
            layer.conv_states[0]=torch.cat([group.chunk(4,1)[rank] for group in groups],dim=1).contiguous()
            layer.recurrent_states[0]=layer.recurrent_states[0].chunk(4,1)[rank].contiguous()
        for key,val in vars(layer).copy().items(): setattr(layer,key,move(val))
        layer.device=device
    return data
with torch.inference_mode():
    original=tp.reduced
    def mark(module):
        module._needs_reduce=True
        return original(module)
    tp.reduced=mark
    owner=model.model.language_model.layers[1].ple.ple_embedding
    owner.ngram_embedding=RankLookup(owner.ngram_embedding)
    if os.getenv("TP_REPLICATE_MIX","1")=="1":
        tp.split_mixer=lambda module,rank,world: None
    tp.shard_and_place(model,rank,4,device)
    prepare_fused_moe(model)
    install_fast(model,use_graphs=False)
    spec=model.speculative=Speculative(model,path,depth=3)
    for module in model.model.language_model.modules():
        if getattr(module,"_needs_reduce",False) and isinstance(module,torch.nn.Linear):
            if module.bias is not None or module.weight.numel()<2000000 or any(x%64 for x in module.weight.shape): continue
            old=module.forward
            def forward(value,base=old):
                y=base(value)
                if value.numel()<=16*value.shape[-1]: dist.all_reduce(y)
                return y
            module.forward=forward
    # This worker only verifies small blocks from a real prefetched request. Retain the exact
    # FP16 expert weights used by that path and release the unused BF16 prefill copies.
    for layer in model.model.language_model.layers:
        experts=layer.mlp.experts
        experts.gate_up_proj=torch.nn.Parameter(experts._fused_gate_up,requires_grad=False)
        experts.down_proj=torch.nn.Parameter(experts._fused_down,requires_grad=False)
    torch.cuda.empty_cache()
    if os.getenv("TP_DRAFT_SHARD","0")=="1":
        from tp_draft_shard import install as split_draft
        split_draft(spec.drafter,rank,quantize=os.getenv("TP_DRAFT_QUANT","0")=="1")
    from native_conv import install as conv_install
    conv_install()
    from hc_fusion import install as hc_install
    hc_install(model)
    hc_install(spec.drafter.model)
    from rms_fusion import install as rms_install
    rms_install(model)
    rms_install(spec.drafter.model)
    from packed_projections import install as pack_install
    pack_install(model)
    if os.getenv("TP_VOCAB","0")=="1":
        from tp_vocab import install as vocab_install
        vocab_install(model,spec,rank)
    from draft_kv import install as install_draft_kv
    if os.getenv("TP_CHECK_KV","1")=="1":
        from check_seed import check
        data=load_state()
        check(spec.drafter,data["tail"][:,1:65],data["history"][:,:64])
        del data
    install_draft_kv(spec.drafter)
    from draft_route import install as install_draft_route
    install_draft_route(spec.drafter)
    from tp_graph import install as install_tp_graph
    install_tp_graph()
    if os.getenv("TP_GDN","0")=="1":
        from tp_gdn import install as install_gdn
        install_gdn(model)
    if os.getenv("TP_MOE_MERGE","0")=="1":
        from moe_merge import install as install_merge
        install_merge(model);install_merge(spec.drafter.model)
    if os.getenv("TP_PIN_NUMA","0")=="1":
        candidates={56+2*rank,57+2*rank,120+2*rank,121+2*rank}
        allowed=candidates.intersection(os.sched_getaffinity(0))
        if allowed:os.sched_setaffinity(0,allowed)
    decode_driver.synchronize=lambda:torch.cuda.synchronize(device)
    if rank: decode_driver.output=lambda **kwargs: None
    warm_depth=None
    for depth,window in json.loads(os.getenv("TP_SWEEP","[[3,512],[3,512],[5,512],[5,512]]")):
        if depth!=warm_depth:
            spec.drafter.graphs.clear();spec.drafter.seed_graphs.clear()
            if hasattr(model,"_warm_verifier"):del model._warm_verifier
            import gc
            gc.collect();torch.cuda.empty_cache()
            warm_depth=depth
        spec.depth=spec.drafter.depth=depth
        os.environ["DRAFT_WINDOW"]=str(window)
        data=load_state()
        dist.barrier()
        if rank==0: print("TP prepared",depth,window,flush=True)
        decode_driver.benchmark(model,tok,data["cache"],data["history"],data["first"],data["tail"],data["length"])
        del data
dist.destroy_process_group()
