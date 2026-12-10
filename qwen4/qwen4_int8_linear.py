"""Kunlun per-row symmetric INT8 projections for short decode blocks."""
from functools import wraps

import kunlun_ops
import torch


class Int8Projection:
    def __init__(self, weight):
        self.data = torch.empty_like(weight, dtype=torch.int8)
        self.maximums = torch.empty((weight.shape[0], 1), device=weight.device, dtype=torch.float32)
        with torch.cuda.device(weight.device):
            for offset in range(0, weight.shape[0], 8192):
                span = slice(offset, offset + 8192)
                kunlun_ops.quant2d(
                    x=weight[span].contiguous(), y=self.data[span], max=self.maximums[span], force_sdnn=True,
                )

    def __call__(self, value):
        matrix = value.reshape(-1, value.shape[-1]).contiguous()
        quantized = torch.empty_like(matrix, dtype=torch.int8)
        max_values = torch.empty((matrix.shape[0], 1), device=matrix.device, dtype=torch.float32)
        output = matrix.new_empty((matrix.shape[0], self.data.shape[0]))
        kunlun_ops.quant2d(x=matrix, y=quantized, max=max_values, force_sdnn=True)
        kunlun_ops.matmul(x=quantized, w=self.data, out=output, x_trans=False, w_trans=True,
                         x_pc_max=max_values, w_pc_max=self.maximums)
        return output.reshape(*value.shape[:-1], self.data.shape[0])


def prepare_linears(root):
    modules = list(root.modules())
    for module in modules:
        if not isinstance(module, torch.nn.Linear) or module.bias is not None:
            continue
        weight = module.weight
        if weight.numel() < 2_000_000 or any(size % 64 for size in weight.shape):
            continue
        projection = Int8Projection(weight)
        original = module.forward

        @wraps(original)
        def forward(value, *, linear=original, candidate=projection):
            if value.numel() > 16 * value.shape[-1]:
                return linear(value)
            return candidate(value)

        module.forward = forward
