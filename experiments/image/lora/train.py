"""Run the unmodified pinned Diffusers trainer on verified local paired data."""
import argparse
import functools
import hashlib
import importlib.util
import json
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parent


def load_rows(root, split):
    rows = [json.loads(line) for line in (root / f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
    for row in rows:
        for key in ('reference', 'target'):
            path = (root / row[key]).resolve()
            assert path.is_relative_to(root.resolve())
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row[key + '_sha256']
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--limit', type=int, default=0, help='Smoke subset; 0 means entire training split')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--accumulation', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--learning-rate', type=float, default=0.0001)
    p.add_argument('--init-adapter', help='Warm-start weights only, with fresh optimizer and new data')
    p.add_argument('--no-gradient-checkpointing', action='store_true')
    p.add_argument('--checkpoint-every', type=int, default=100)
    p.add_argument('--keep-checkpoints', type=int, default=6)
    p.add_argument('--resume')
    a = p.parse_args()
    data, model, output = map(pathlib.Path, (a.data, a.model, a.output))
    assert 0 < a.steps <= 2000 and 0 < a.rank <= 64
    assert 0 < a.batch_size <= 4 and 0 < a.learning_rate <= 0.001
    if output.exists() and not a.resume:
        raise FileExistsError('Choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    train, test = load_rows(data, 'train'), load_rows(data, 'test')
    dev = load_rows(data, 'dev') if (data / 'dev.jsonl').exists() else []
    for key in ('offer_id', 'original_sha256'):
        assert not {r[key] for r in train} & {r[key] for r in test}, 'Train/test leakage'
        assert not {r[key] for r in train} & {r[key] for r in dev}, 'Train/dev leakage'
        assert not {r[key] for r in dev} & {r[key] for r in test}, 'Dev/test leakage'
    if a.limit:
        train = train[:a.limit]
    assert train
    assert (model / 'download-verification.json').exists(), 'Finish pinned base download first'
    lock = json.loads((ROOT / 'vendor/source-lock.json').read_text())
    script = ROOT / 'vendor' / lock['script']
    assert hashlib.sha256(script.read_bytes()).hexdigest() == lock['sha256']
    status = dict(status='starting', steps=a.steps, pairs=len(train),
        products=len({r['offer_id'] for r in train}), rank=a.rank,
        batch_size=a.batch_size, learning_rate=a.learning_rate,
        gradient_checkpointing=not a.no_gradient_checkpointing,
        trainer=lock, started_epoch=time.time(), source_data_sha256=hashlib.sha256((data / 'train.jsonl').read_bytes()).hexdigest())
    (output / 'run.json').write_text(json.dumps(status, indent=2))
    try:
        import torch
        import datasets
        from accelerate import Accelerator
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.set_num_threads(8)
        if a.init_adapter:
            from safetensors.torch import load_file
            from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
            adapter_file = pathlib.Path(a.init_adapter) / 'pytorch_lora_weights.safetensors'
            initial = load_file(str(adapter_file))
            assert all(k.startswith('transformer.') for k in initial)
            initial = {k.removeprefix('transformer.'): v for k,v in initial.items()}
            add_adapter = Flux2Transformer2DModel.add_adapter

            @functools.wraps(add_adapter)
            def initialize_adapter(self, *args, **kwargs):
                result = add_adapter(self, *args, **kwargs)
                expected = get_peft_model_state_dict(self)
                assert set(expected) == set(initial), 'Warm-start adapter keys differ'
                assert all(expected[k].shape == initial[k].shape for k in expected)
                set_peft_model_state_dict(self, initial, adapter_name='default')
                restored = get_peft_model_state_dict(self)
                assert all(torch.equal(restored[k].detach().cpu(), initial[k].to(restored[k].dtype)) for k in expected)
                status.update(initial_adapter_sha256=hashlib.sha256(adapter_file.read_bytes()).hexdigest(),
                    initial_adapter_loaded_exactly=True)
                print(json.dumps(dict(event='warm_start_loaded', tensors=len(initial))), flush=True)
                return result

            Flux2Transformer2DModel.add_adapter = initialize_adapter
        original_loader = datasets.load_dataset

        def paired_loader(name, *args, **kwargs):
            if name != '__local_product_edit_pairs__':
                return original_loader(name, *args, **kwargs)
            values = dict(image=[str(data / r['target']) for r in train],
                condition=[str(data / r['reference']) for r in train],
                text=[r['instruction'] for r in train])
            ds = datasets.Dataset.from_dict(values).cast_column('image', datasets.Image()).cast_column('condition', datasets.Image())
            return datasets.DatasetDict(train=ds)

        datasets.load_dataset = paired_loader
        # Text encoder is frozen. Reuse identical prompt outputs exactly, rather
        # than running Qwen once per duplicate instruction in the upstream cache.
        encode = Flux2KleinPipeline.encode_prompt
        prompt_cache = {}

        @functools.wraps(encode)
        def cached_encode(self, *args, **kwargs):
            prompts = kwargs.get('prompt')
            if not args and isinstance(prompts, list) and all(isinstance(p,str) for p in prompts):
                outputs = []
                for prompt in prompts:
                    one = dict(kwargs, prompt=prompt)
                    key = repr(((), one))
                    if key not in prompt_cache:
                        prompt_cache[key] = encode(self, **one)
                    outputs.append(prompt_cache[key])
                embeddings = torch.cat([v[0] for v in outputs],dim=0)
                ids = torch.cat([v[1] for v in outputs],dim=0) if outputs[0][1].ndim==3 else outputs[0][1]
                return embeddings, ids
            key = repr((args, kwargs))
            if key not in prompt_cache:
                prompt_cache[key] = encode(self, *args, **kwargs)
            return prompt_cache[key]

        Flux2KleinPipeline.encode_prompt = cached_encode
        backward = Accelerator.backward

        def finite_backward(self, loss, **kwargs):
            if not torch.isfinite(loss.detach()).all().item():
                raise FloatingPointError('Non-finite training loss')
            return backward(self, loss, **kwargs)

        Accelerator.backward = finite_backward
        logger = Accelerator.log

        def logged(self, values, step=None, **kwargs):
            row = dict(event='train_step', step=step, elapsed_seconds=time.time() - status['started_epoch'], **values)
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            if step is not None and (step <= 3 or step % 25 == 0):
                print(json.dumps(row), flush=True)
            return logger(self, values, step=step, **kwargs)

        Accelerator.log = logged
        sys.argv = [str(script), '--pretrained_model_name_or_path', str(model),
            '--dataset_name', '__local_product_edit_pairs__', '--image_column', 'image',
            '--cond_image_column', 'condition', '--caption_column', 'text',
            '--output_dir', str(output), '--resolution', '512', '--center_crop',
            '--train_batch_size', str(a.batch_size), '--gradient_accumulation_steps', str(a.accumulation),
            '--rank', str(a.rank), '--lora_alpha', str(a.rank),
            '--lora_layers', 'to_q,to_k,to_v,to_out.0,to_qkv_mlp_proj',
            '--max_train_steps', str(a.steps), '--learning_rate', str(a.learning_rate),
            '--lr_scheduler', 'constant', '--lr_warmup_steps', '0',
            '--mixed_precision', 'bf16', '--cache_latents',
            '--checkpointing_steps', str(min(a.checkpoint_every, a.steps)), '--checkpoints_total_limit', str(a.keep_checkpoints),
            '--optimizer', 'AdamW', '--report_to', 'none', '--seed', '1707',
            '--skip_final_inference']
        if a.resume:
            sys.argv += ['--resume_from_checkpoint', a.resume]
        if not a.no_gradient_checkpointing:
            sys.argv += ['--gradient_checkpointing']
        spec = importlib.util.spec_from_file_location('pinned_product_trainer', script)
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        trainer.args = trainer.parse_args(sys.argv[1:])
        # Accelerate 1.11 accepts None, but rejects the CLI string "none".
        trainer.args.report_to = None
        trainer.main(trainer.args)
        weights = output / 'pytorch_lora_weights.safetensors'
        assert weights.is_file()
        status.update(status='completed', weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), unique_prompts=len(prompt_cache))
    except BaseException:
        status.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        status['elapsed_seconds'] = time.time() - status['started_epoch']
        (output / 'run.json').write_text(json.dumps(status, indent=2))
        print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
