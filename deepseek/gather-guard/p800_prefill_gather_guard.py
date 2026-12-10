"""Prefill-only workaround for the Kunlun two-dimensional int64 gather."""
from __future__ import annotations

from contextlib import nullcontext
import logging
import os
from pathlib import Path
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode


logger = logging.getLogger(__name__)
_MIN_CONTEXT = int(os.environ.get("P800_GATHER_GUARD_MIN_CONTEXT", "131072"))
_GATHER = torch.ops.aten.gather.default
_GATHER_OUT = torch.ops.aten.gather.out
_LOGGED_CALLERS = set()


def _gather_metadata_on_cpu(source, dim, index):
    return torch.gather(source.cpu(), dim, index.to(device="cpu", dtype=torch.long))


class KunlunGatherGuard(TorchDispatchMode):
    def __init__(self, context_length):
        super().__init__()
        self.context_length = context_length

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in (_GATHER, _GATHER_OUT):
            return func(*args, **kwargs)
        source, dim, index = args[:3]
        if (
            source.device.type != "cuda"
            or source.layout != torch.strided
            or source.dtype != torch.int64
            or source.ndim != 2
            or index.ndim != 2
            or index.dtype not in (torch.int32, torch.int64)
            or source.device != index.device
            or dim not in (-2, -1, 0, 1)
            or kwargs.get("sparse_grad", False)
        ):
            return func(*args, **kwargs)
        if func is _GATHER_OUT:
            out = kwargs["out"]
            if out.device != source.device or out.dtype != source.dtype:
                return func(*args, **kwargs)
        caller = traceback.extract_stack(limit=12)[-2]
        site = (caller.filename, caller.lineno)
        if site not in _LOGGED_CALLERS:
            _LOGGED_CALLERS.add(site)
            logger.warning(
                "Kunlun int64 gather CPU fallback: context=%d source=%s index=%s dim=%d at %s:%d",
                self.context_length,
                tuple(source.shape),
                tuple(index.shape),
                dim,
                Path(caller.filename).name,
                caller.lineno,
            )
        try:
            result = _gather_metadata_on_cpu(source, dim, index)
        except RuntimeError:
            logger.exception(
                "Kunlun int64 gather fallback rejected input at %s:%d, context=%d",
                Path(caller.filename).name,
                caller.lineno,
                self.context_length,
            )
            raise
        if func is _GATHER_OUT:
            if out.shape != result.shape:
                out.resize_(result.shape)
            out.copy_(result)
            return out
        return result.to(device=source.device)


def gather_guard_for_prefill(forward_batch):
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return nullcontext()
    lengths = forward_batch.seq_lens_cpu
    if lengths is None or not lengths.numel():
        return nullcontext()
    context_length = int(lengths.max())
    if context_length < _MIN_CONTEXT:
        return nullcontext()
    return KunlunGatherGuard(context_length)

