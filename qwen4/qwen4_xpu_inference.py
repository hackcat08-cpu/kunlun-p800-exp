"""Load and smoke-test Qwen4 BF16 with CPU-resident n-gram weights."""
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from qwen4_kunlun_kernels import install, prepare_fused_moe
from qwen4_pipeline import place_pipeline

MODEL_DIR = Path("/model")
DEVICE = torch.device("cuda:0")


def load_model():
    install(use_experts=True)
    torch.set_num_threads(12)
    torch.set_float32_matmul_precision("highest")
    expected_devices = int(os.environ.get("QWEN4_XPU_COUNT", "1"))
    if torch.cuda.device_count() != expected_devices or expected_devices not in (1, 4):
        raise RuntimeError(f"Expected {expected_devices} mapped P800 devices, saw {torch.cuda.device_count()}")
    devices = [torch.device("cuda", i) for i in range(expected_devices)]
    required_gib = 82 if expected_devices == 1 else 24
    for device in devices:
        available, _ = torch.cuda.mem_get_info(device)
        if available < required_gib * 2**30:
            raise RuntimeError(f"Insufficient free HBM on {device}: {available / 2**30:.1f} GiB")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR / "tokenizer-compat", local_files_only=True, trust_remote_code=False
    )
    model, loading = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
        use_kernels=False,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"Incomplete checkpoint: {loading}")
    embedding_owner = model.model.language_model.layers[1].ple.ple_embedding
    table = embedding_owner.ngram_embedding
    embedding_owner.ngram_embedding = None
    try:
        if expected_devices == 4:
            place_pipeline(model, devices)
        else:
            model.to(DEVICE)
    finally:
        embedding_owner.ngram_embedding = table
    print(json.dumps({
        "ngram_device": str(table.weight.device),
        "input_embedding_device": str(model.get_input_embeddings().weight.device),
        "xpu_allocated_gib": {
            str(device): round(torch.cuda.memory_allocated(device) / 2**30, 2) for device in devices
        },
        "decoder_devices": [str(next(layer.parameters()).device) for layer in model.model.language_model.layers],
    }), flush=True)
    prepare_fused_moe(model)
    if os.environ.get("QWEN4_FAST") in {"eager", "graphs", "full", "stages", "mtp"}:
        from qwen4_xpu_fast import install as install_fast
        install_fast(model, use_graphs=os.environ["QWEN4_FAST"] in {"graphs", "full", "mtp"},
                     graph_attention=os.environ["QWEN4_FAST"] in {"full", "mtp"})
        if os.environ["QWEN4_FAST"] == "stages":
            from qwen4_xpu_stages import install_stages
            install_stages(model)
        if os.environ["QWEN4_FAST"] == "mtp":
            from qwen4_xpu_mtp import Speculative
            model.speculative = Speculative(model, MODEL_DIR, depth=int(os.environ.get("QWEN4_MTP_DEPTH", "3")))
    if int(os.environ.get("QWEN4_LONG_CONTEXT", "8192")) > 8192:
        from qwen4_xpu_long import install as install_long
        install_long()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, messages, max_new_tokens=24, temperature=0):
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        enable_thinking=False,
    ).to(DEVICE)
    prompt_length = inputs.input_ids.shape[1]
    context_limit = int(os.environ.get("QWEN4_LONG_CONTEXT", "8192"))
    if prompt_length + max_new_tokens > context_limit:
        raise ValueError(f"Prompt and completion exceed the {context_limit}-token context limit")
    sampling = {"do_sample": temperature > 0}
    if temperature > 0:
        sampling["temperature"] = temperature
    start = time.monotonic()
    draft_stats = {}
    trigger = int(os.environ.get("QWEN4_LONG_TRIGGER", "8192"))
    if context_limit > 8192 and prompt_length + max_new_tokens > trigger:
        from qwen4_xpu_long import generate as generate_long
        ids, draft_stats = generate_long(model, inputs.input_ids, max_new_tokens, temperature)
        generated = None
    elif os.environ.get("QWEN4_FAST") in {"eager", "graphs", "full", "stages", "mtp"}:
        from qwen4_xpu_fast import short_request
        budget = model.config.text_config.indexer_budget
        can_speculate = (hasattr(model, "speculative") and not temperature and prompt_length > 1
                         and prompt_length + max_new_tokens + model.speculative.depth <= budget)
        flag = short_request.set(prompt_length + max_new_tokens <= budget)
        try:
            if can_speculate:
                ids, draft_stats = model.speculative.generate(inputs, max_new_tokens)
                generated = None
            else:
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, **sampling)
        finally:
            short_request.reset(flag)
    else:
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, **sampling)
    new_tokens = generated[0, prompt_length:].cpu() if generated is not None else ids
    elapsed = time.monotonic() - start
    return {
        "text": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "prompt_tokens": prompt_length,
        "completion_tokens": len(new_tokens),
        "elapsed_s": round(elapsed, 3),
        "tokens_per_second_including_prefill": round(len(new_tokens) / elapsed, 2),
        **draft_stats,
    }


if __name__ == "__main__":
    loaded_at = time.monotonic()
    model, tokenizer = load_model()
    print(f"Load seconds: {time.monotonic() - loaded_at:.2f}", flush=True)
    for prompt in ("17 + 25 等于多少？只回答数字。", "用一句中文介绍绍兴。"):
        print(json.dumps(generate(model, tokenizer, [{"role": "user", "content": prompt}]), ensure_ascii=False), flush=True)
