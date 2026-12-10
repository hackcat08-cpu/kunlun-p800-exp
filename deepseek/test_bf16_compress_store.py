import torch
from sglang_kunlun.kernels.dsv4_torch_shim import _store_compress_kv_int8
cache=torch.zeros((2,4*512),dtype=torch.bfloat16)
values=torch.arange(2*512,dtype=torch.float32).reshape(2,512).div(100).to(torch.bfloat16)
_store_compress_kv_int8(cache.view(torch.uint8),torch.tensor([3,7]),values,page_size=4)
assert torch.equal(cache.view(-1,512)[torch.tensor([3,7])],values)
assert torch.count_nonzero(cache.view(-1,512)[torch.tensor([0,1,2,4,5,6])])==0
assert cache.isfinite().all()
print('PASS: uint8 view of BF16 cache preserves values and untouched slots',flush=True)
