"""Make a native Kunlun W8A8 copy of DeepSeek V4.1 Flash 1017."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import time

import torch


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offsets: tuple[int, int]


EXPERT = re.compile(r"(?:layers|mtp)\.\d+\.ffn\.experts\.\d+\.w[123]\.weight")
ENGRAM = re.compile(r"layers\.\d+\.engram\.embed\.weight")
DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
    "I32": torch.int32, "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16,
    "F32": torch.float32, "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.uint8,
}
FP4_VALUES = torch.tensor(
    [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)
BLOCK = 32


def read_header(path):
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header in {path}")
        raw = json.loads(handle.read(size))
    tensors = {
        name: Tensor(name, item["dtype"], tuple(item["shape"]), tuple(item["data_offsets"]))
        for name, item in raw.items() if name != "__metadata__"
    }
    if max(t.offsets[1] for t in tensors.values()) + size + 8 != path.stat().st_size:
        raise ValueError(f"Safetensors data length does not match header in {path}")
    return size + 8, tensors


def tensor_view(data, start, tensor):
    count = math.prod(tensor.shape)
    return torch.frombuffer(
        data, dtype=DTYPES[tensor.dtype], count=count, offset=start + tensor.offsets[0]
    ).reshape(tensor.shape)


def generated_tensors(tensors):
    converted_scales = {
        name: name[:-7] + ".scale" for name, tensor in tensors.items()
        if name.endswith(".weight") and (tensor.dtype == "F8_E4M3" or EXPERT.fullmatch(name))
    }
    for name, companion in converted_scales.items():
        if companion not in tensors or tensors[companion].dtype != "F8_E8M0":
            raise ValueError(f"Missing FP8/MXFP4 scale {companion} for {name}")
    consumed = set(converted_scales.values())
    for name, tensor in tensors.items():
        if name in consumed:
            continue
        if EXPERT.fullmatch(name):
            if tensor.dtype != "I8":
                raise ValueError(f"Expected packed MXFP4 at {name}, found {tensor.dtype}")
            rows, half = tensor.shape
            yield tensor, "I8", (rows, half * 2), ("F32", (rows, 1))
        elif ENGRAM.fullmatch(name):
            rows, cols = tensor.shape
            yield tensor, "I8", (rows, cols), ("BF16", (rows, 1))
        elif name in converted_scales:
            yield tensor, "F16", tensor.shape, None
        else:
            yield tensor, tensor.dtype, tensor.shape, None


def output_header(units):
    header = {}
    cursor = 0

    def add(name, dtype, shape):
        nonlocal cursor
        size = math.prod(shape) * torch.empty((), dtype=DTYPES[dtype]).element_size()
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + size]}
        cursor += size

    for tensor, dtype, shape, new_scale in units:
        add(tensor.name, dtype, shape)
        if new_scale:
            add(tensor.name[:-7] + ".weight_scale", *new_scale)
    return header, cursor


def decode_e8m0(scale):
    exponent = scale.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)


def encode_int8(dense, scale_dtype=torch.float32):
    scale = dense.abs().amax(dim=-1, keepdim=True).div(127)
    scale = scale.clamp_min_(torch.finfo(scale_dtype).tiny).to(scale_dtype)
    quantized = dense.div_(scale.float()).round_().clamp_(-127, 127).to(torch.int8)
    return quantized, scale


def convert_expert(weight, scales):
    rows, half = weight.shape
    packed = weight.view(torch.uint8)
    components = torch.stack((packed & 15, packed >> 4), dim=-1)
    dense = FP4_VALUES[components.long()].reshape(rows, half * 2)
    grouped = dense.reshape(rows, -1, BLOCK)
    if grouped.shape[:2] != scales.shape:
        raise ValueError(f"MXFP4 scale shape {tuple(scales.shape)} for {tuple(weight.shape)}")
    grouped.mul_(decode_e8m0(scales).unsqueeze(-1))
    values, scale = encode_int8(dense)
    return values, scale


def decode_block_fp8(weight, scales):
    rows, cols = weight.shape
    expected = (math.ceil(rows / BLOCK), math.ceil(cols / BLOCK))
    if scales.shape != expected:
        raise ValueError(f"FP8 scale shape {tuple(scales.shape)} for {tuple(weight.shape)}")
    scaled = decode_e8m0(scales).repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return weight.float().mul_(scaled[:rows, :cols]).to(torch.float16)


def write_tensor(output, offset, tensor):
    output.seek(offset)
    output.write(memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B"))


def write_engram(output, weight_offset, scale_offset, weight, scales):
    rows, cols = weight.shape
    if cols % BLOCK or scales.shape != (rows, cols // BLOCK):
        raise ValueError("Unexpected Engram block geometry")
    step = 65_536
    for lo in range(0, rows, step):
        hi = min(lo + step, rows)
        chunk = weight[lo:hi].float().reshape(hi - lo, -1, BLOCK)
        chunk.mul_(decode_e8m0(scales[lo:hi]).unsqueeze(-1))
        quantized, scale = encode_int8(chunk.reshape(hi - lo, cols), torch.bfloat16)
        write_tensor(output, weight_offset + lo * cols, quantized)
        write_tensor(output, scale_offset + lo * 2, scale)


def convert_shard(source, destination):
    base, tensors = read_header(source)
    units = list(generated_tensors(tensors))
    header, total_size = output_header(units)
    if destination.exists():
        _, existing = read_header(destination)
        expected = {key: (value["dtype"], value["shape"]) for key, value in header.items()}
        if expected == {key: (value.dtype, value.shape) for key, value in existing.items()}:
            return destination.name, header, total_size
        raise ValueError(f"Existing conversion is incompatible: {destination}")
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    data_start = len(encoded) + 8
    temp = destination.with_suffix(".partial")
    with source.open("rb") as original, temp.open("wb") as output:
        data = mmap.mmap(original.fileno(), 0, access=mmap.ACCESS_COPY)
        try:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            output.truncate(data_start + total_size)
            origin = memoryview(data)
            for tensor, out_dtype, _, new_scale in units:
                name = tensor.name
                offset = data_start + header[name]["data_offsets"][0]
                if tensor.dtype != "F8_E4M3" and not new_scale:
                    begin, end = tensor.offsets
                    output.seek(offset)
                    output.write(origin[base + begin:base + end])
                    continue
                weight = tensor_view(data, base, tensor)
                source_scale = tensor_view(data, base, tensors[name[:-7] + ".scale"])
                if new_scale:
                    scale_offset = data_start + header[name[:-7] + ".weight_scale"]["data_offsets"][0]
                    if ENGRAM.fullmatch(name):
                        write_engram(output, offset, scale_offset, weight, source_scale)
                    else:
                        quantized, scale = convert_expert(weight, source_scale)
                        write_tensor(output, offset, quantized)
                        write_tensor(output, scale_offset, scale)
                else:
                    assert out_dtype == "F16"
                    write_tensor(output, offset, decode_block_fp8(weight, source_scale))
                del weight, source_scale
            del origin
        finally:
            data.close()
    temp.replace(destination)
    return destination.name, header, total_size


def converted_config(config):
    channel = {"num_bits": 8, "strategy": "channel", "symmetric": True,
               "type": "int", "dynamic": False, "group_size": None}
    dynamic = {"num_bits": 8, "strategy": "token", "symmetric": True,
               "type": "int", "dynamic": True, "group_size": None}
    config["quantization_config"] = {
        "quant_method": "compressed-tensors", "quantization_status": "compressed",
        "format": "int-quantized",
        "config_groups": {"expert_w8a8": {
            "targets": ["Linear"], "weights": channel, "input_activations": dynamic,
        }},
        "ignore": [r"re:^(?!.*\.experts\.\d+\.(gate_proj|up_proj|down_proj)$).*$"],
    }
    return config


def configure_worker(threads):
    torch.set_num_threads(threads)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def convert(source, target, workers, threads):
    target.mkdir(exist_ok=True)
    raw_index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = set(raw_index["weight_map"].values())
    settings = converted_config(json.loads((source / "config.json").read_text()))
    write_json(target / "config.json", settings)
    for path in source.iterdir():
        if path.name.startswith(".") or path.name in {"config.json", "model.safetensors.index.json"}:
            continue
        if (path.is_file() and path.suffix in {".json", ".md", ".jinja", ".txt"}) or path.name in {"encoding", "inference", "LICENSE"}:
            link = target / path.name
            if not link.exists():
                link.symlink_to(path)

    weights = {}
    sum_bytes = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_worker, initargs=(threads,)) as pool:
        running = {}
        while shards or running:
            for name in sorted(shards):
                if len(running) >= workers:
                    break
                if (source / name).exists():
                    job = pool.submit(convert_shard, source / name, target / name)
                    running[job] = name
                    shards.remove(name)
            if not running:
                time.sleep(12)
                continue
            finished, _ = wait(running, timeout=12, return_when=FIRST_COMPLETED)
            for job in finished:
                name, header, size = job.result()
                assert name == running.pop(job)
                if weights.keys() & header.keys():
                    raise ValueError(f"Duplicate weights in {name}")
                weights.update({key: name for key in header})
                sum_bytes += size
                print("CONVERTED", name, size, "files", 48 - len(shards) - len(running), flush=True)
    write_json(target / "model.safetensors.index.json", {"metadata": {"total_size": sum_bytes}, "weight_map": weights})
    print("COMPLETE", len(weights), sum_bytes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    convert(args.source.resolve(), args.target.resolve(), args.workers, args.threads)
