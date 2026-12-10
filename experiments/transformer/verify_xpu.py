import time

import torch


def timed(label, fn):
    started = time.monotonic()
    value = fn()
    torch.cuda.synchronize()
    print(f"{label}: {time.monotonic() - started:.3f}s {value}", flush=True)
    return value


print("torch", torch.__version__, flush=True)
print("available", torch.cuda.is_available(), "count", torch.cuda.device_count(), flush=True)
x = timed("allocate", lambda: torch.ones((16, 16), device="cuda"))
timed("add", lambda: (x + x).sum().item())
timed("matmul", lambda: (x @ x).sum().item())
