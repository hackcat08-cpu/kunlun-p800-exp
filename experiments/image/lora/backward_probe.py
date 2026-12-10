"""Test real Flux2 blocks/PEFT backward on one already-isolated device."""
import argparse
import importlib.metadata
import json
import pathlib
import time
import traceback


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    a = p.parse_args()
    output = pathlib.Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'running', 'scope': 'tiny random Flux2; hardware compatibility, not quality'}
    started = time.monotonic()
    try:
        import torch
        from diffusers import Flux2Transformer2DModel
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        result['device'] = torch.cuda.get_device_name(0)
        result['versions'] = {n: importlib.metadata.version(n) for n in ('torch', 'diffusers', 'peft')}
        torch.manual_seed(17)
        model = Flux2Transformer2DModel(in_channels=128, out_channels=128, num_layers=1,
            num_single_layers=1, attention_head_dim=128, num_attention_heads=2,
            joint_attention_dim=128, timestep_guidance_channels=256,
            axes_dims_rope=(32, 32, 32, 32), guidance_embeds=False).to('cuda', dtype=torch.bfloat16)
        model.requires_grad_(False)
        config = LoraConfig(r=8, lora_alpha=8, target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'])
        model.add_adapter(config)
        # Match official mixed-precision training: FP32 adapter parameters.
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        model.enable_gradient_checkpointing()
        model.train()
        params = [v for v in model.parameters() if v.requires_grad]
        before = [v.detach().cpu().clone() for v in params]
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        ids = torch.zeros((32, 4), device='cuda')
        ids[:, 1] = torch.arange(32, device='cuda')
        inputs = dict(hidden_states=torch.randn(1, 32, 128, device='cuda', dtype=torch.bfloat16),
            encoder_hidden_states=torch.randn(1, 16, 128, device='cuda', dtype=torch.bfloat16),
            timestep=torch.tensor([0.5], device='cuda'), img_ids=ids,
            txt_ids=torch.zeros((16, 4), device='cuda'), return_dict=False)
        target = torch.randn(1, 32, 128, device='cuda')
        result['steps'] = []
        for step in range(3):
            prediction = model(**inputs)[0]
            loss = (prediction.float() - target).square().mean()
            loss.backward()
            grads = [p.grad for p in params if p.grad is not None]
            assert grads and all(torch.isfinite(g).all().item() for g in grads)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            assert torch.isfinite(loss).item() and norm.item() > 0
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            result['steps'].append({'loss': loss.item(), 'gradient_norm': norm.item()})
        assert any(not torch.equal(p.detach().cpu(), b) for p, b in zip(params, before))
        state = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}
        from safetensors.torch import save_file, load_file
        save_file(state, str(output / 'probe_adapter.safetensors'))
        set_peft_model_state_dict(model, load_file(str(output / 'probe_adapter.safetensors')))
        restored = get_peft_model_state_dict(model)
        assert all(torch.equal(v, restored[k].detach().cpu()) for k, v in state.items())
        result.update(status='passed', updated_parameters=True, save_reload_exact=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        result.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        result['seconds'] = time.monotonic() - started
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
