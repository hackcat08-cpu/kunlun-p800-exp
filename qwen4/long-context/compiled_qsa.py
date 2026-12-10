import ctypes
from pathlib import Path
import torch
_lib=ctypes.CDLL(str(Path(__file__).resolve().parent/"kernel-dev/libqwen4_qsa.so"))
_call=_lib.qwen4_qsa_launch_stream
_call.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
_call.restype=ctypes.c_int
def reduce(raw,slots):
    rows,heads,groups=raw.shape
    assert heads==4 and raw.dtype==torch.float32 and slots.dtype==torch.int64
    assert raw.is_contiguous() and slots.is_contiguous() and slots.numel()==rows
    out=raw.new_empty(rows,groups)
    with torch.cuda.device(raw.device):
        rc=_call(raw.data_ptr(),slots.data_ptr(),out.data_ptr(),rows,groups,torch.cuda.current_stream(raw.device).cuda_stream)
    if rc: raise RuntimeError(f"Kunlun QSA reduction failed with status {rc}")
    return out
