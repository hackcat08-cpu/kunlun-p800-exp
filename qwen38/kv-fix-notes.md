# KV cache repair

The Qwen3.5 model-level dtype calculator omitted mamba_ssm_cache_dtype,
while Qwen3NextGatedDeltaNet.get_state_dtype passes it. The model config
requests float32 SSM state, so the planner used float16 while the layer
allocated float32. Pass the same configured dtype to both calculators.

For this model, convolution state: (3, 10240); recurrent state: (48,128,128).
FP16/FP16 requires 1,634,304 bytes; FP16/FP32 requires 3,207,168 bytes.
The original 400-token attention page holds only 1,638,400 bytes.
Keep the cache size assertion intact. Actual inference validation pending.

The fixed planner produces a 784-token attention block and 592 Mamba cache
blocks. max-num-seqs is set to 256 to leave cache headroom. The Kunlun
attention operator cannot capture the default large graph batches with this
hybrid cache layout, so max_cudagraph_capture_size is limited to 8. Both
PIECEWISE and FULL graphs capture successfully for batches 1, 2, 4 and 8;
larger batches remain schedulable and use the dynamic path.

xspeedgate_ops 1.5.1 registers weak_ref_tensor under
torch.ops.xspeedgate_ops, while vLLM 0.25.1 calls torch.ops._C. The runtime
compatibility shim falls back to the xspeedgate namespace.

Validated on Qwen3.8-27B with 128K max context: 24.7 generated tokens/s for a
68-token response and 58.1 aggregate generated tokens/s for eight concurrent
short requests.
