import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = "/qwen/model"

print("device", torch.cuda.is_available(), torch.cuda.device_count(), flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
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
print("lora_ok trainable_million", round(trainable / 1e6, 2), flush=True)

inputs = tokenizer(
    "请用一句话说明什么是机器学习。",
    return_tensors="pt",
).to("cuda")
inputs["labels"] = inputs["input_ids"].clone()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=2e-4,
)
started = time.time()
optimizer.zero_grad(set_to_none=True)
outputs = model(**inputs)
print("forward_loss", float(outputs.loss.detach().cpu()), flush=True)
outputs.loss.backward()
print("backward_ok", flush=True)
optimizer.step()
print("optimizer_ok", flush=True)
torch.cuda.synchronize()
print(
    "train_step_ok seconds", round(time.time() - started, 1),
    "allocated_gib", round(torch.cuda.memory_allocated() / 2**30, 2),
    flush=True,
)
