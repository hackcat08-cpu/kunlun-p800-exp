import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "/qwen/model"
DATA_PATH = "/qwen/datasets/alpaca_gpt4_zh/alpaca_gpt4_data_zh.json"
OUTPUT_DIR = Path("/qwen/output/alpaca-gpt4-zh-lora-full")
CHECKPOINT_DIR = Path("/qwen/output/alpaca-gpt4-zh-lora-full-checkpoints")
MAX_LENGTH = 1024
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
SAVE_EVERY_STEPS = 1000


def apply_chat(tokenizer, messages, add_generation_prompt):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def make_messages(row):
    user = row["instruction"]
    if row.get("input"):
        user = f"{user}\n{row['input']}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": row["output"]},
    ]


def encode_row(tokenizer, row):
    messages = make_messages(row)
    prompt_text = apply_chat(tokenizer, messages[:1], add_generation_prompt=True)
    full_text = apply_chat(tokenizer, messages, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to("cuda")
    attention_mask = encoded["attention_mask"].to("cuda")
    labels = input_ids.clone()
    prompt_len = min(len(prompt_ids), labels.shape[1])
    labels[:, :prompt_len] = -100
    if torch.all(labels == -100):
        labels[:, -1] = input_ids[:, -1]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


print("device", torch.cuda.is_available(), torch.cuda.device_count(), flush=True)
with open(DATA_PATH, encoding="utf-8") as f:
    rows = json.load(f)
print("dataset_samples", len(rows), flush=True)

random.Random(3407).shuffle(rows)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map={"": "cuda"},
)
model.config.use_cache = False
model = get_peft_model(
    model,
    LoraConfig(
        r=8,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    ),
)
model.train()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("lora_trainable_million", round(trainable / 1e6, 2), flush=True)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
)
total_steps = math.ceil(len(rows) / GRADIENT_ACCUMULATION)
optimizer.zero_grad(set_to_none=True)
started = time.time()

for step, start in enumerate(range(0, len(rows), GRADIENT_ACCUMULATION), start=1):
    chunk = rows[start : start + GRADIENT_ACCUMULATION]
    step_loss = 0.0
    for row in chunk:
        batch = encode_row(tokenizer, row)
        outputs = model(**batch)
        loss = outputs.loss / len(chunk)
        step_loss += float(loss.detach().cpu())
        loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if step == 1 or step % 100 == 0 or step == total_steps:
        elapsed = time.time() - started
        rate = step / max(elapsed, 1e-6)
        eta_h = (total_steps - step) / max(rate, 1e-6) / 3600
        print(
            "step", step, "/", total_steps,
            "rows", min(start + len(chunk), len(rows)), "/", len(rows),
            "loss", round(step_loss, 6),
            "elapsed_h", round(elapsed / 3600, 2),
            "eta_h", round(eta_h, 2),
            "allocated_gib", round(torch.cuda.memory_allocated() / 2**30, 2),
            flush=True,
        )

    if step % SAVE_EVERY_STEPS == 0:
        checkpoint = CHECKPOINT_DIR / f"step-{step}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        print("checkpoint_saved", checkpoint, flush=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT_DIR)
print("saved", OUTPUT_DIR, flush=True)
print("finished_hours", round((time.time() - started) / 3600, 2), flush=True)
