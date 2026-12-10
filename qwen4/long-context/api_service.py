"""Private text endpoint for the P800 BF16 deployment."""
import os
import socket
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
import torch

from qwen4_xpu_inference import generate, load_model

MODEL_ID = "Qwen4-35B-A3B"
CONTEXT_LENGTH = int(os.environ.get("QWEN4_LONG_CONTEXT", "8192"))
MAX_OUTPUT_TOKENS = min(32768, CONTEXT_LENGTH - 1)
app = FastAPI()
generation_lock = threading.Lock()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: float = Field(default=0, ge=0, le=2)
    stream: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "backend": "kunlun-p800", "context_length": CONTEXT_LENGTH}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local", "context_length": CONTEXT_LENGTH}]}


@app.post("/v1/chat/completions")
def completions(request: ChatRequest):
    if request.model != MODEL_ID:
        raise HTTPException(404, "Unknown model")
    if request.stream:
        raise HTTPException(400, "This endpoint requires stream=false")
    count = request.max_completion_tokens or request.max_tokens or 256
    try:
        with generation_lock:
            result = generate(model, tokenizer, [msg.model_dump() for msg in request.messages],
                              max_new_tokens=count, temperature=request.temperature)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    num_tokens = result["completion_tokens"]
    prompt_tokens = result["prompt_tokens"]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID,
        "choices": [{
            "index": 0, "message": {"role": "assistant", "content": result["text"]},
            "finish_reason": "length" if num_tokens == count else "stop",
        }],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": num_tokens,
                  "total_tokens": prompt_tokens + num_tokens},
        "timings": {key: result[key] for key in (
            "elapsed_s", "drafted", "accepted_drafts", "rounds", "prefill_s", "draft_s", "verify_s", "refresh_s", "round_stamps", "decode_seconds"
        ) if key in result},
    }


if __name__ == "__main__":
    model, tokenizer = load_model()
    result = generate(model, tokenizer, [{"role": "user", "content": "17加25等于多少？只回答数字。"}],
                      max_new_tokens=12)
    print("Qwen4 P800 startup sample:", result, flush=True)
    if "42" not in result["text"]:
        raise RuntimeError("Startup inference returned an unexpected answer")
    reserve = int(os.environ.get("QWEN4_VALIDATE_CAPACITY", "0"))
    if reserve:
        from qwen4_xpu_long import generate as generate_long
        with torch.inference_mode():
            check = tokenizer.apply_chat_template(
                [{"role": "user", "content": "17加25等于多少？只回答数字。"}], tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False,
            ).input_ids.to(model.get_input_embeddings().weight.device)
            output, _ = generate_long(model, check, 8, temperature=0, reserve_context=reserve)
            answer = tokenizer.decode(output, skip_special_tokens=True)
        if "42" not in answer:
            raise RuntimeError(f"Unexpected answer in context allocation check: {answer!r}")
        print(f"Qwen4 full KV capacity validated at {reserve} slots; answer {answer!r}", flush=True)
    port = int(os.environ.get("QWEN4_PORT", "8045"))
    if os.environ.get("QWEN4_WAIT_FOR_PORT") == "1":
        print(f"Qwen4 warmup passed; waiting for port {port}", flush=True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) != 0:
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"Port {port} did not become available")
    uvicorn.run(app, host="127.0.0.1", port=port)
