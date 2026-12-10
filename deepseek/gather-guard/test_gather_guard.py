import argparse
from types import SimpleNamespace
import logging
import os

import torch

import p800_prefill_gather_guard as safeguard
from p800_prefill_gather_guard import (
    KunlunGatherGuard,
    _gather_metadata_on_cpu,
    gather_guard_for_prefill,
)

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
device = torch.device(args.device)
logging.basicConfig(level=logging.WARNING)
if args.device == "cuda":
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.005, 0)
    call_count = [0]
    original = safeguard._gather_metadata_on_cpu

    def observed(*args):
        call_count[0] += 1
        return original(*args)

    safeguard._gather_metadata_on_cpu = observed
    probe = torch.tensor([[8, 9], [4, 2]], device=device)
    probe_columns = torch.tensor([[1], [0]], device=device)
    with KunlunGatherGuard(419584):
        result = torch.gather(probe, 1, probe_columns)
    assert call_count[0] == 1, "Device gather did not enter the CPU fallback"
    assert result.cpu().tolist() == [[9], [4]]

generator = torch.Generator().manual_seed(20261209)
base = torch.randint(1 << 33, 1 << 43, (15, 4096), generator=generator)
source_cpu = base[:, ::2]
columns = torch.randint(2048, (15, 15), generator=generator)
columns[0, :3] = torch.tensor([0, 2047, 2047])
rows = torch.randint(15, (15, 15), generator=generator)
num_cases = 0
for source, dim, index in (
    (source_cpu, 1, columns),
    (source_cpu, -1, columns[:, :7]),
    (source_cpu, 0, rows),
    (source_cpu, -2, rows[:3, :]),
    (source_cpu, 1, columns[:, :0]),
    (source_cpu[:0], 1, columns[:0]),
):
    expected = torch.gather(source, dim, index)
    for index_dtype in (torch.int64, torch.int32):
        input_device = source.to(device)
        index_device = index.to(device=device, dtype=index_dtype)
        actual = _gather_metadata_on_cpu(input_device, dim, index_device)
        assert torch.equal(actual, expected)
        if args.device == "cuda":
            calls_before = call_count[0]
            with KunlunGatherGuard(419584):
                result = torch.gather(input_device, dim, index_device)
                out = torch.empty(expected.shape, dtype=source.dtype, device=device)
                returned = torch.gather(input_device, dim, index_device, out=out)
            assert call_count[0] == calls_before + 2
            assert result.device == input_device.device
            assert returned is out
            assert torch.equal(result.cpu(), expected)
            assert torch.equal(out.cpu(), expected)
        num_cases += 1

for invalid in (-1, 2048):
    wrong = columns.clone()
    wrong[0, 0] = invalid
    try:
        _gather_metadata_on_cpu(source_cpu.to(device), 1, wrong.to(device))
    except RuntimeError as error:
        assert "out of bounds" in str(error), str(error)
    else:
        raise AssertionError(f"accepted out-of-bounds index {invalid}")

def batch(length, eager_prefill=True):
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor([length]),
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: eager_prefill),
    )

assert isinstance(gather_guard_for_prefill(batch(419584)), KunlunGatherGuard)
assert not isinstance(gather_guard_for_prefill(batch(16384)), KunlunGatherGuard)
assert not isinstance(gather_guard_for_prefill(batch(419584, False)), KunlunGatherGuard)
assert not isinstance(gather_guard_for_prefill(SimpleNamespace(
    seq_lens_cpu=None,
    forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
)), KunlunGatherGuard)
if args.device == "cuda":
    torch.cuda.synchronize()
print(f"{args.device}: {num_cases} reference equivalence cases, invalid index and prefill gating checks passed")

