"""Native fused normalized top-k for draft proposals; target verification keeps its reference tie ordering."""
import torch,kunlun_ops
import torch.nn.functional as F
def install(draft):
    router=draft.model.layers[0].mlp.gate
    if not router.norm_topk_prob or router.num_experts>512:return
    original=router.forward
    def forward(x):
        if x.numel()>16*x.shape[-1]:return original(x)
        logits=F.linear(x.reshape(-1,router.hidden_dim),router.weight)
        shape=(logits.shape[0],router.top_k)
        weights=torch.empty(shape,device=x.device,dtype=torch.float32)
        ids=torch.empty(shape,device=x.device,dtype=torch.int32)
        kunlun_ops.moe_softmax_topk_norm(logits.float(),weights,ids,None,True)
        return logits,weights.bfloat16(),ids
    router.forward=forward
