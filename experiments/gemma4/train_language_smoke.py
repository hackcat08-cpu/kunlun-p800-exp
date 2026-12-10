import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_PATH = "/workspace/model"
DATA_PATH = "/workspace/cache/latex_ocr_train.parquet"

print("device", torch.cuda.is_available(), torch.cuda.device_count(), flush=True)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map={"": "cuda"},
)

config = LoraConfig(
    r=8,
    lora_alpha=8,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r".*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
)
model = get_peft_model(model, config)
model.train()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("lora_ok trainable_million", round(trainable / 1e6, 2), flush=True)

dataset = load_dataset("parquet", data_files=DATA_PATH, split="train")
sample = dataset[0]
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Write the LaTeX representation for this image."},
        ],
    },
    {"role": "assistant", "content": [{"type": "text", "text": sample["text"]}]},
]
input_text = processor.apply_chat_template(messages, add_generation_prompt=False)
inputs = processor(
    sample["image"],
    input_text,
    add_special_tokens=False,
    return_tensors="pt",
).to("cuda")
labels = inputs["input_ids"].clone()
labels[labels == processor.tokenizer.pad_token_id] = -100
inputs["labels"] = labels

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
print("synchronize_ok", flush=True)
print(
    "train_step_ok seconds", round(time.time() - started, 1),
    "allocated_gib", round(torch.cuda.memory_allocated() / 2**30, 2),
    flush=True,
)
