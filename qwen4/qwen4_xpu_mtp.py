"""Greedy Qwen4 multi-token prediction with BF16 verification on P800."""
import copy
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

from qwen4_int8_linear import Int8Projection, prepare_linears
from qwen4_kunlun_kernels import prepare_fused_moe
from qwen4_xpu_fast import AttentionBuffers, Graph
from qwen4_xpu_verify import Verifier, install_trace


class DraftWeights(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.width = width
        self.streams = config.hc_count
        draft_config = copy.deepcopy(config)
        draft_config.layer_types = ["full_attention"]
        draft_config.ple_layer_ids = []
        draft_config.num_hidden_layers = 1
        self.fc_embedding = torch.nn.Linear(width, width, bias=False)
        self.fc_hidden = torch.nn.Linear(width, width, bias=False)
        self.pre_fc_norm_embedding = qwen4.Qwen4MoeTextRMSNorm(width, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = qwen4.Qwen4MoeTextRMSNorm(width * self.streams, eps=config.rms_norm_eps)
        self.layers = torch.nn.ModuleList([qwen4.Qwen4MoeTextDecoderLayer(draft_config, 0)])
        self.hyper_connection_mixer = qwen4.Qwen4MoeTextGatedResidual(draft_config, use_combine=False)

    @classmethod
    def from_weights(cls, config, directory, device):
        with torch.device("meta"):
            draft = cls(config)
        index = json.loads((Path(directory) / "model.safetensors.index.json").read_text())["weight_map"]
        names = {key: shard for key, shard in index.items() if key.startswith("mtp.")}
        weights = {}
        for shard in sorted(set(names.values())):
            with safe_open(str(Path(directory) / shard), framework="pt", device="cpu") as checkpoint:
                for name, filename in names.items():
                    if shard == filename:
                        weights[name.removeprefix("mtp.")] = checkpoint.get_tensor(name).to(device)
        draft.load_state_dict(weights, strict=True, assign=True)
        return draft.eval()


class Drafter:
    def __init__(self, model, directory, depth):
        text = model.model.language_model
        self.device = next(text.layers[-1].parameters()).device
        self.embedding = text.embed_tokens.weight.to(self.device)
        self.output = model.lm_head.weight.to(self.device)
        self.int8_output = Int8Projection(self.output) if os.environ.get("QWEN4_INT8_DRAFT") == "1" else None
        self.config = text.config
        self.model = DraftWeights.from_weights(self.config, directory, self.device)
        prepare_fused_moe(self.model)
        self.rotary = copy.deepcopy(text.rotary_emb).to(self.device)
        self.graphs = {}
        self.depth = depth
        self.seed_graphs = {}

    def forward(self, token, previous, slots, buffer):
        torch.cuda.set_device(self.device)
        token_embedded = F.embedding(token, self.embedding)
        token_hidden = self.model.fc_embedding(self.model.pre_fc_norm_embedding(token_embedded))
        hidden = self.model.pre_fc_norm_hidden(previous).unflatten(-1, (self.model.streams, self.model.width))
        hidden = (self.model.fc_hidden(hidden) + token_hidden.unsqueeze(-2)).flatten(-2)
        positions = (slots + 1).view(1, 1, -1).expand(3, 1, -1)
        pos_emb = self.rotary(token_hidden, positions)
        buffer.index = slots
        return self.model.layers[0](hidden, position_embeddings=pos_emb, cache=buffer)

    def make_cache(self, bucket):
        base = torch.empty((1, self.config.num_key_value_heads, 0, self.config.head_dim),
                           device=self.device, dtype=torch.bfloat16)
        return AttentionBuffers(base, base, bucket)

    def prefill(self, tokens, hidden, bucket):
        torch.cuda.set_device(self.device)
        if bucket not in self.graphs:
            self.graphs[bucket] = (None, self.make_cache(bucket))
        _, buffer = self.graphs[bucket]
        slots = torch.arange(tokens.shape[1], device=self.device)
        self.forward(tokens.to(self.device), hidden.to(self.device), slots, buffer)

    def propose(self, token, hidden, position, bucket):
        torch.cuda.set_device(self.device)
        graph, buffer = self.graphs[bucket]
        slot = torch.full((1,), position - 1, device=self.device, dtype=torch.long)
        inputs = (token.to(self.device), hidden.to(self.device), slot)
        if graph is None:
            def body(next_token, previous_hidden, first_slot):
                tokens = [next_token]
                for delta in range(self.depth):
                    previous_hidden = self.forward(next_token, previous_hidden, first_slot + delta, buffer)
                    mixed = self.model.hyper_connection_mixer(previous_hidden)
                    logits = self.int8_output(mixed) if self.int8_output else F.linear(mixed, self.output)
                    next_token = logits.argmax(-1)
                    tokens.append(next_token)
                return torch.cat(tokens, dim=-1)
            graph = Graph(body, inputs)
            self.graphs[bucket] = (graph, buffer)
        return graph(*inputs)

    def commit_tail(self, ids, hidden, offset, bucket):
        torch.cuda.set_device(self.device)
        _, buffer = self.graphs[bucket]
        width = ids.shape[1]
        slots = torch.arange(offset - 1, offset - 1 + width, device=self.device)
        args = (ids.to(self.device), hidden.to(self.device), slots)
        key = bucket, width
        if key not in self.seed_graphs:
            self.seed_graphs[key] = Graph(lambda tokens, history, index: self.forward(tokens, history, index, buffer), args)
        self.seed_graphs[key](*args)


class Speculative:
    def __init__(self, model, directory, depth=3):
        self.model = model
        self.verifier = Verifier(model)
        self.drafter = Drafter(model, directory, depth)
        if os.environ.get("QWEN4_INT8_TARGET") == "1":
            prepare_linears(model.model.language_model)
        self.refresh_draft = os.environ.get("QWEN4_REFRESH_DRAFT") == "1"
        self.depth = depth
        install_trace()

    def prefill(self, inputs):
        saved = []
        mixer = self.model.model.language_model.hyper_connection_mixer
        hook = mixer.register_forward_pre_hook(lambda _, args: saved.append(args[0]))
        try:
            output = self.model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
        finally:
            hook.remove()
        return output.logits.argmax(-1), saved[-1], output.cache

    def generate(self, inputs, limit, on_tokens=None):
        started = perf_counter()
        first, history, cache = self.prefill(inputs)
        prompt_len = inputs.input_ids.shape[1]
        bucket = max(128, 1 << (prompt_len + limit + self.depth).bit_length())
        self.drafter.prefill(inputs.input_ids[:, 1:], history[:, :-1], bucket)
        base_hidden = history[:, -1:]
        prefill_time = perf_counter() - started
        refreshed_time = 0.0
        offset = prompt_len
        emitted = []
        draft_count = accepted_count = rounds = 0
        draft_time = verify_time = 0.0
        eos = self.model.generation_config.eos_token_id
        end_ids = {eos} if isinstance(eos, int) else set(eos or [])

        while len(emitted) < limit:
            tick = perf_counter()
            trial = self.drafter.propose(first, base_hidden, offset, bucket)
            draft_time += perf_counter() - tick
            tick = perf_counter()
            predictions, true_hidden, state = self.verifier.run(trial.to(self.verifier.primary), cache, offset)
            expected = predictions[0].tolist()
            values = trial[0].tolist()
            verify_time += perf_counter() - tick
            accepted = 1
            while accepted < len(values) and expected[accepted - 1] == values[accepted]:
                accepted += 1
            draft_count += self.depth
            accepted_count += accepted - 1
            rounds += 1
            previous_count=len(emitted)
            for token in values[:accepted]:
                emitted.append(token)
                if token in end_ids or len(emitted) == limit:
                    break
            if on_tokens is not None:on_tokens(emitted[previous_count:])
            if emitted[-1] in end_ids or len(emitted) == limit:
                break

            self.verifier.commit(cache, state, offset, len(values), accepted)
            if self.refresh_draft:
                refresh_started = perf_counter()
                torch.cuda.set_device(true_hidden.device)
                verified_history = torch.cat((base_hidden.to(true_hidden.device), true_hidden[:, :accepted - 1]), dim=1)
                self.drafter.commit_tail(trial[:, :accepted], verified_history, offset, bucket)
                refreshed_time += perf_counter() - refresh_started
            elif accepted > self.depth:
                # The last proposal was verified but never fed back through the draft layer.
                self.drafter.commit_tail(trial[:, -1:], true_hidden[:, accepted - 2:accepted - 1],
                                         offset + accepted - 1, bucket)
            offset += accepted
            first = predictions[:, accepted - 1:accepted]
            base_hidden = true_hidden[:, accepted - 1:accepted]
        return emitted, {"drafted": draft_count, "accepted_drafts": accepted_count, "rounds": rounds,
                         "prefill_s": round(prefill_time, 3), "draft_s": round(draft_time, 3),
                         "verify_s": round(verify_time, 3), "refresh_s": round(refreshed_time, 3)}
