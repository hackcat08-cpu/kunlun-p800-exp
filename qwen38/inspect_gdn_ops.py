import torch
import kunlun_ops


def describe(name, tensor):
    finite = torch.isfinite(tensor)
    max_abs = tensor.float().abs().max().item()
    print(
        f"{name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"finite={finite.all().item()} bad={(~finite).sum().item()} "
        f"max_abs={max_abs:.6e}"
    )


print("torch", torch.__version__)
print("operator", kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2)

device = "cuda"
b, t, h, hv, k_dim, v_dim = 1, 1, 4, 4, 64, 128
dtype = torch.float16

torch.manual_seed(0)
q = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
k = torch.randn(b, t, h, k_dim, device=device, dtype=dtype)
v = torch.randn(b, t, hv, v_dim, device=device, dtype=dtype)
g = torch.randn(b, t, hv, device=device, dtype=dtype)
beta = torch.randn(b, t, hv, device=device, dtype=dtype)
state = torch.randn(b, hv, v_dim, k_dim, device=device, dtype=torch.float32) * 1e6

o, state_out = kunlun_ops.fused_recurrent_gated_delta_rule_fwdv2(
    q.contiguous(),
    k.contiguous(),
    v.contiguous(),
    g.contiguous(),
    beta.contiguous(),
    k_dim**-0.5,
    state,
    inplace_final_state=True,
    cu_seqlens=None,
    h0_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel=False,
    is_h0_transposed=True,
)
torch.cuda.synchronize()
describe("q", q)
describe("state", state)
describe("o", o)
describe("state_out", state_out)
