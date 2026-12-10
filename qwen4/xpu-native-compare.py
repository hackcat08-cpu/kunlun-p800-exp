import time
import torch
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts
from qwen4_kunlun_kernels import experts

torch.manual_seed(123)
config = Qwen4MoeTextConfig(hidden_size=2048, num_experts=256, moe_intermediate_size=512)
layer = Qwen4MoeTextExperts(config).to(device="cuda", dtype=torch.bfloat16)
with torch.inference_mode():
    for weight in layer.parameters():
        weight.normal_(std=0.02)
    for tokens in (1, 24, 64):
        x = torch.randn((tokens, 2048), device="cuda", dtype=torch.bfloat16)
        ids = torch.rand(tokens, config.num_experts).topk(8, dim=-1).indices.cuda()
        weights = torch.rand((tokens, 8), dtype=torch.float32).softmax(-1).to(device="cuda", dtype=torch.bfloat16)
        a = time.monotonic()
        ref = layer(x, ids, weights).float().cpu()
        b = time.monotonic()
        output = experts(layer, x, ids, weights).float().cpu()
        c = time.monotonic()
        rel = ((output-ref).square().mean() / ref.square().mean()).sqrt().item()
        print(tokens, "eager/native milliseconds", round((b-a)*1000,2), round((c-b)*1000,2),
              "relative RMS", rel, "max", (ref-output).abs().max().item(), flush=True)
        assert rel < 0.02
