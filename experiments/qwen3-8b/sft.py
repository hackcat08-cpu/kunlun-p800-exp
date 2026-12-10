import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "/qwen/model"
DATA_PATH = "/qwen/datasets/alpaca_gpt4_zh/alpaca_gpt4_data_zh.json"
OUTPUT_DIR = Path("/qwen/output/alpaca-gpt4-zh-lora")
MAX_SAMPLES = 500
MAX_STEPS = 60
MAX_LENGTH = 1024
GRADIENT_ACCUMULATION = 4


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
    rows = json.load(f)[:MAX_SAMPLES]
print("dataset_samples", len(rows), flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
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
    lr=2e-4,
)
randomizer = random.Random(3407)
randomizer.shuffle(rows)
optimizer.zero_grad(set_to_none=True)
started = time.time()

for step in range(1, MAX_STEPS + 1):
    step_loss = 0.0
    for micro_step in range(GRADIENT_ACCUMULATION):
        row = rows[(step * GRADIENT_ACCUMULATION + micro_step) % len(rows)]
        batch = encode_row(tokenizer, row)
        outputs = model(**batch)
        loss = outputs.loss / GRADIENT_ACCUMULATION
        step_loss += float(loss.detach().cpu())
        loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if step == 1 or step % 5 == 0:
        print(
            "step", step,
            "loss", round(step_loss, 6),
            "elapsed_s", round(time.time() - started, 1),
            "allocated_gib", round(torch.cuda.memory_allocated() / 2**30, 2),
            flush=True,
        )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT_DIR)
print("saved", OUTPUT_DIR, flush=True)

model.eval()
model.config.use_cache = True
test_row = rows[0]
test_prompt = apply_chat(tokenizer, make_messages(test_row)[:1], add_generation_prompt=True)
test_inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")
with torch.inference_mode():
    generated = model.generate(**test_inputs, max_new_tokens=96, do_sample=False)
new_tokens = generated[0, test_inputs["input_ids"].shape[1] :]
print("inference", tokenizer.decode(new_tokens, skip_special_tokens=True), flush=True)
print("finished_seconds", round(time.time() - started, 1), flush=True)
