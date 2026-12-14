"""Frozen Qwen tools: textual action selection, directly generated latent content.

Uses the existing schedule/walk/question-chain runtime. Clinical message and
CoT content are continuous vectors. Agent IDs, chosen actions, routing, and
numerical prediction readouts remain structured control information.

Output-to-input alignment is a fixed regularized vocabulary-table least-squares
map, following the input/output alignment idea in LatentMAS, arXiv:2511.20639.
This is not a reproduction of its cross-agent KV-cache transfer. Here aligned
message vectors are inserted into the receiving agent's input sequence.
There is no training, outcome access, random learned module, or trained mask.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import torch
import torch.nn.functional as F

from backbones import VectorBackbone, _prepare_inputs_for_vlm, is_oom_error
from tools import Toolbox, check_fields, generation_settings, json_object, nonempty_text


PROTOCOL = "frozen_latent_actions_v1"
START, END = "<|object_ref_start|>", "<|object_ref_end|>"
DEFAULTS = {"message_steps": 32, "reasoning_steps": 32, "alignment_ridge": 0.0001,
            "alignment_cache_dir": None, "save_vectors": True}


def validate_frozen_settings(value, args):
    check_fields(value, DEFAULTS, "latent_content")
    result = {**DEFAULTS, **value}
    for name in ("message_steps", "reasoning_steps"):
        if isinstance(result[name], bool) or not isinstance(result[name], int) or result[name] < 1:
            raise ValueError(f"latent_content.{name} must be a positive integer.")
    ridge = result["alignment_ridge"]
    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("alignment_ridge must be finite and positive.")
    if not isinstance(result["save_vectors"], bool):
        raise ValueError("save_vectors must be boolean.")
    if result["alignment_cache_dir"] is not None and not isinstance(result["alignment_cache_dir"], str):
        raise ValueError("alignment_cache_dir must be a path string or null.")
    if args.mode != "inference" or args.training_method != "none":
        raise ValueError("Frozen latent baselines require --mode inference --training_method none.")
    if getattr(args, "latent_checkpoint", None) or getattr(args, "agent_checkpoints", None):
        raise ValueError("Frozen latent baselines must not load trained agent or latent checkpoints.")
    if "qwen2.5-vl" not in args.model_id.lower():
        raise ValueError("Frozen latent content currently supports Qwen2.5-VL.")
    return result


def expand_markers(ids, tokenizer, stored, start_id, end_id, placeholder_id):
    """Replace exact marker spans with ordinary placeholder IDs of equal length
    to the stored vectors. Actual vectors are inserted after embedding lookup.
    Returns Python data so marker integrity is independently testable.
    """
    expanded, insertions, cursor = [], [], 0
    while cursor < len(ids):
        if ids[cursor] != start_id:
            if ids[cursor] == end_id:
                raise ValueError("Unmatched latent message end marker.")
            expanded.append(ids[cursor]); cursor += 1
            continue
        try:
            stop = ids.index(end_id, cursor + 1)
        except ValueError as error:
            raise ValueError("Unclosed latent message marker.") from error
        if start_id in ids[cursor + 1:stop]:
            raise ValueError("Nested latent message marker.")
        key = tokenizer.decode(ids[cursor + 1:stop], skip_special_tokens=False).strip()
        if key not in stored:
            raise ValueError("A latent marker refers to no message in this patient's state.")
        value = stored[key]["vectors"]
        if value.ndim != 2 or len(value) < 1:
            raise ValueError("Stored latent messages must be nonempty vector sequences.")
        insertions.append((len(expanded), len(value), key))
        expanded.extend([placeholder_id] * len(value))
        cursor = stop + 1
    return expanded, insertions


class FixedAlignment:
    def __init__(self, bridge, config):
        self.bridge = bridge
        incoming, outgoing = bridge.embedding.weight, bridge.head.weight
        if incoming.shape != outgoing.shape:
            raise ValueError("Fixed alignment requires matching input/output vocabulary table shapes.")
        sample = torch.linspace(0, incoming.shape[0] - 1, 17, device=incoming.device).long()
        digest = hashlib.sha256()
        for weight in (incoming, outgoing):
            digest.update(weight.index_select(0, sample.to(weight.device)).detach().float().cpu().numpy().tobytes())
        self.identity = {"protocol": PROTOCOL, "backbone": bridge.provenance(),
            "shape": list(incoming.shape), "weights_sample_sha256": digest.hexdigest(),
            "relative_ridge": config["alignment_ridge"]}
        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        directory = Path(config["alignment_cache_dir"]).expanduser() if config["alignment_cache_dir"] else (
            Path(__file__).resolve().parent / "results" / "frozen_alignment_cache")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{key}.pt"
        if self.path.exists():
            print(f"Loading fixed vocabulary alignment: {self.path}", flush=True)
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            if saved.get("identity") != self.identity:
                raise ValueError("Fixed alignment cache identity differs from the loaded backbone.")
            matrix, input_norm = saved["matrix"], saved["input_norm"]
        else:
            from tqdm import tqdm
            print("Computing fixed vocabulary alignment from existing Qwen weights; no patient data...", flush=True)
            width = incoming.shape[1]
            gram = torch.zeros((width, width), device=bridge.device, dtype=torch.float32)
            cross = torch.zeros_like(gram)
            norm_sum = 0.0
            with torch.inference_mode():
                for start in tqdm(range(0, len(incoming), 4096), desc="Fixed alignment", unit="chunk"):
                    x = outgoing[start:start + 4096].detach().to(device=bridge.device, dtype=torch.float32)
                    y = incoming[start:start + 4096].detach().to(device=bridge.device, dtype=torch.float32)
                    gram.addmm_(x.T, x)
                    cross.addmm_(x.T, y)
                    norm_sum += float(y.norm(dim=-1).sum())
                penalty = config["alignment_ridge"] * gram.diagonal().mean()
                gram.diagonal().add_(penalty)
                matrix = torch.linalg.solve(gram, cross).cpu()
                input_norm = norm_sum / len(incoming)
            if not torch.isfinite(matrix).all() or not math.isfinite(input_norm) or input_norm <= 0:
                raise RuntimeError("Cannot cache a nonfinite fixed vocabulary alignment.")
            temporary = self.path.with_name(self.path.name + "." + uuid4().hex + ".tmp")
            try:
                torch.save({"identity": self.identity, "matrix": matrix, "input_norm": input_norm}, temporary)
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)
        if matrix.shape != (incoming.shape[1], incoming.shape[1]) or not torch.isfinite(matrix).all():
            raise ValueError("Invalid fixed alignment matrix.")
        if not math.isfinite(float(input_norm)) or input_norm <= 0:
            raise ValueError("Invalid fixed alignment input norm.")
        self.matrix = matrix.to(device=bridge.device, dtype=torch.float32)
        self.input_norm = float(input_norm)

    def __call__(self, hidden):
        value = hidden.to(device=self.matrix.device, dtype=torch.float32) @ self.matrix
        norms = value.norm(dim=-1, keepdim=True)
        if not torch.isfinite(value).all() or (norms == 0).any():
            raise RuntimeError("Fixed alignment returned nonfinite or zero vectors.")
        return (value * (self.input_norm / norms)).to(device=self.bridge.device, dtype=self.bridge.dtype)


class FrozenBackend:
    def __init__(self, args, model, processor, config):
        self.args, self.model, self.processor = args, model, processor
        self.bridge = VectorBackbone(model, processor)
        self.config = config
        tokenizer = self.bridge.tokenizer
        self.start_id, self.end_id = tokenizer.convert_tokens_to_ids(START), tokenizer.convert_tokens_to_ids(END)
        vocabulary = tokenizer.get_vocab()
        if START not in vocabulary or END not in vocabulary or self.start_id == self.end_id:
            raise ValueError("The Qwen tokenizer lacks the required single-token message delimiters.")
        self.alignment = FixedAlignment(self.bridge, config)
        stop = set()
        for owner in (getattr(model, "generation_config", None), model.config, tokenizer):
            value = getattr(owner, "eos_token_id", None)
            stop.update([value] if isinstance(value, int) else (value or []))
        for name in ("<|im_end|>", "<|endoftext|>"):
            if name in vocabulary:
                stop.add(vocabulary[name])
        self.eos = stop

    def prepare(self, prompts, stores):
        bridge = self.bridge
        if not prompts or len(prompts) != len(stores):
            raise ValueError("Supply one patient message store per nonempty prompt batch.")
        prepared = _prepare_inputs_for_vlm(prompts, self.processor, bridge.device, self.args.model_id)
        if prepared.get("pixel_values_videos") is not None or prepared.get("video_grid_thw") is not None:
            raise ValueError("This clinical latent baseline supports images and text, not video.")
        grid, pixels = prepared.get("image_grid_thw"), prepared.get("pixel_values")
        visual = None
        if pixels is not None:
            visual = bridge.visual(pixels.to(device=bridge.device, dtype=next(bridge.visual.parameters()).dtype),
                                   grid_thw=grid.to(bridge.device))
            if isinstance(visual, (list, tuple)):
                visual = torch.cat(list(visual), 0) if all(isinstance(v, torch.Tensor) and v.ndim == 2 for v in visual) else visual[0]
            elif not isinstance(visual, torch.Tensor):
                visual = getattr(visual, "pooler_output", None)
            if not isinstance(visual, torch.Tensor) or visual.ndim != 2 or visual.shape[1] != bridge.width:
                raise ValueError("Unexpected Qwen visual feature layout.")
        sequences, positions, next_positions, counts = [], [], [], []
        grid_cursor = feature_cursor = 0
        image_id, vision_start = self.model.config.image_token_id, self.model.config.vision_start_token_id
        rope_owner = self.model if hasattr(self.model, "get_rope_index") else self.model.model
        for i, stored in enumerate(stores):
            raw = prepared["input_ids"][i][prepared["attention_mask"][i].bool()].detach().cpu().tolist()
            ids, insertions = expand_markers(raw, bridge.tokenizer, stored, self.start_id, self.end_id,
                                             bridge.tokenizer.pad_token_id)
            token_ids = torch.tensor([ids], device=bridge.device, dtype=torch.long)
            embedded = bridge.embedding(token_ids)[0].detach().clone()
            for start, length, key in insertions:
                value = stored[key]["vectors"]
                if value.shape[1] != bridge.width or not torch.isfinite(value).all():
                    raise ValueError("Invalid latent input vector width or values.")
                embedded[start:start + length] = value.to(embedded)
            image_tokens = ids.count(image_id)
            image_count = sum(a == vision_start and b == image_id for a, b in zip(ids, ids[1:]))
            row_grid = grid[grid_cursor:grid_cursor + image_count] if image_count and grid is not None else None
            if image_tokens:
                if visual is None or row_grid is None:
                    raise ValueError("Image tokens have no corresponding visual features/grid.")
                embedded[token_ids[0] == image_id] = visual[feature_cursor:feature_cursor + image_tokens].to(embedded)
            feature_cursor += image_tokens
            grid_cursor += image_count
            pos, delta = rope_owner.get_rope_index(input_ids=token_ids,
                image_grid_thw=row_grid, attention_mask=torch.ones_like(token_ids))
            sequences.append(embedded)
            positions.append(pos[:, 0])
            next_positions.append(len(ids) + int(delta.reshape(-1)[0]))
            counts.append({"input_tokens": len(ids), "latent_input_tokens": sum(n for _, n, _ in insertions),
                           "latent_occurrences": len(insertions), "image_tokens": image_tokens})
        if grid is not None and grid_cursor != len(grid):
            raise ValueError("Image grids were not mapped exactly once to their batch rows.")
        if visual is not None and feature_cursor != len(visual):
            raise ValueError("Image features were not mapped exactly once to their batch rows.")
        maximum = max(map(len, sequences))
        embeddings = torch.stack([F.pad(s, (0, 0, maximum - len(s), 0)) for s in sequences])
        masks = torch.tensor([[0] * (maximum - len(s)) + [1] * len(s) for s in sequences], device=bridge.device, dtype=torch.long)
        pos = torch.stack([F.pad(p, (maximum - p.shape[1], 0)) for p in positions], dim=1)
        return embeddings, masks, pos, torch.tensor(next_positions, device=bridge.device, dtype=torch.long), counts

    def prefill(self, prompts, stores, steps, use_cache=True):
        embedded, mask, pos, next_pos, counts = self.prepare(prompts, stores)
        self.bridge._check_length(embedded.shape[1] + steps)
        output = self.bridge.decoder(inputs_embeds=embedded, attention_mask=mask, position_ids=pos,
            cache_position=torch.arange(embedded.shape[1], device=self.bridge.device),
            use_cache=use_cache, return_dict=True)
        return output.last_hidden_state[:, -1], getattr(output, "past_key_values", None), mask, next_pos, counts

    def step(self, vectors, past, mask, next_pos, offset):
        if past is None:
            raise RuntimeError("Qwen returned no KV cache for latent/text continuation.")
        position = next_pos + offset
        output = self.bridge.decoder(inputs_embeds=vectors[:, None], attention_mask=mask,
            position_ids=position[None, :, None].expand(3, -1, -1),
            cache_position=torch.tensor([mask.shape[1] - 1], device=self.bridge.device),
            past_key_values=past, use_cache=True, return_dict=True)
        return output.last_hidden_state[:, -1], output.past_key_values

    def latent(self, prompts, stores, steps):
        hidden, past, mask, next_pos, counts = self.prefill(prompts, stores, steps)
        values = []
        for i in range(steps):
            aligned = self.alignment(hidden)
            values.append(aligned)
            if i + 1 < steps:
                mask = torch.cat((mask, mask.new_ones((len(prompts), 1))), -1)
                hidden, past = self.step(aligned, past, mask, next_pos, i)
        return torch.stack(values, dim=1).detach().cpu(), counts

    def logits(self, hidden):
        value = self.bridge.head(hidden.to(self.bridge.head.weight.device)).float()
        if not torch.isfinite(value).all():
            raise RuntimeError("Nonfinite frozen baseline logits.")
        return value

    def binary(self, prompts, stores):
        hidden, _, _, _, counts = self.prefill(prompts, stores, 0, use_cache=False)
        logits = self.logits(hidden)
        probabilities = logits[:, [self.processor.no_token_id, self.processor.yes_token_id]].softmax(-1)[:, 1]
        top = logits.argmax(-1).detach().cpu().tolist()
        return [{"probability": float(p), "prediction": "Yes" if p >= .5 else "No",
                 "top_token": self.bridge.tokenizer.decode([token], skip_special_tokens=True)}
                for p, token in zip(probabilities.detach().cpu().tolist(), top)], counts

    def text(self, prompts, stores, settings):
        limit = settings["max_new_tokens"]
        hidden, past, mask, next_pos, counts = self.prefill(prompts, stores, limit)
        generated = [[] for _ in prompts]
        done = torch.zeros(len(prompts), device=self.bridge.device, dtype=torch.bool)
        for i in range(limit):
            scores = self.logits(hidden)
            if settings["do_sample"]:
                scores = scores / settings["temperature"]
                if settings["top_k"] > 0:
                    threshold = scores.topk(min(settings["top_k"], scores.shape[-1]), dim=-1).values[:, -1:]
                    scores = scores.masked_fill(scores < threshold, -torch.inf)
                if settings["top_p"] < 1:
                    ordered, indices = scores.sort(descending=True, dim=-1)
                    remove = ordered.softmax(-1).cumsum(-1) > settings["top_p"]
                    remove[:, 1:] = remove[:, :-1].clone(); remove[:, 0] = False
                    scores = scores.masked_fill(torch.zeros_like(remove).scatter(1, indices, remove), -torch.inf)
                tokens = torch.multinomial(scores.softmax(-1), 1).squeeze(-1)
            else:
                tokens = scores.argmax(-1)
            for row, token in enumerate(tokens.detach().cpu().tolist()):
                if not bool(done[row]):
                    generated[row].append(token)
                    if token in self.eos:
                        done[row] = True
            if bool(done.all()) or i + 1 == limit:
                break
            tokens = torch.where(done.to(tokens.device), torch.full_like(tokens, self.bridge.tokenizer.pad_token_id), tokens)
            embedded = self.bridge.embedding(tokens.to(self.bridge.device))
            mask = torch.cat((mask, (~done)[:, None].to(mask)), -1)
            hidden, past = self.step(embedded, past, mask, next_pos, i)
        return [self.bridge.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in generated], counts


class FrozenLatentToolbox(Toolbox):
    def __init__(self, args, model, processor, card):
        super().__init__(args, model, processor, card)
        self.settings = validate_frozen_settings(card["latent_content"], args)
        self.backend = FrozenBackend(args, model, processor, self.settings)
        (self.root / "frozen_backend.json").write_text(json.dumps({"protocol": PROTOCOL,
            "settings": self.settings, "backbone": self.backend.bridge.provenance(),
            "fixed_alignment": self.backend.alignment.identity, "alignment_cache": str(self.backend.alignment.path),
            "latent_steps_are_deterministic": True, "temperatures_apply_to_text_selection": True,
            "answerable_field": "null: no separate answerability classifier is added",
            "trained_weights_loaded": False}, indent=2))

    def new_state(self, patient):
        state = super().new_state(patient)
        state["latent_messages"] = {}
        return state

    def _text(self, states, agent_id, purpose, make_prompt, parse):
        if purpose == "execute_answer":
            def parse(state, text):
                value = json_object(text)
                nonempty_text(value["answer"], "latent answer marker")
                return {"answer": value["answer"], "answerable": None}
        return super()._text(states, agent_id, purpose, make_prompt, parse)

    def _register(self, state, agent_id, purpose, vectors):
        key = uuid4().hex
        state["latent_messages"][key] = {"vectors": vectors, "sender": agent_id, "purpose": purpose}
        path = self._vector_path(state)
        self.event(state, "latent_content_generated", agent_id, message_id=key, operation=purpose,
            vector_shape=list(vectors.shape), dtype=str(vectors.dtype),
            mean_l2_norm=float(vectors.float().norm(dim=-1).mean()),
            vector_file=str(path) if self.settings["save_vectors"] else None,
            output_to_input_alignment="fixed_vocabulary_least_squares", clinical_text_decoded=False)
        return START + key + END

    def _vector_path(self, state):
        key = hashlib.sha256(state["stay_id"].encode()).hexdigest()[:24]
        return self.root / "latent_messages" / f"{key}.pt"

    def aggregate(self, state):
        if self.settings["save_vectors"]:
            path = self._vector_path(state)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
            try:
                torch.save({"protocol": PROTOCOL, "stay_id": state["stay_id"],
                    "messages": state["latent_messages"]}, temporary)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            self.event(state, "latent_messages_saved", vector_file=str(path), messages=len(state["latent_messages"]))
        return super().aggregate(state)

    def _call(self, states, agent_id, purpose, prompts, binary=False):
        generation = generation_settings(self.args, self.agents[agent_id], list(self.agents).index(agent_id))
        latent = not binary and purpose != "select_tool"
        steps = self.settings["reasoning_steps" if purpose == "assessment" else "message_steps"]
        started = time.perf_counter()
        context = {"call_id": uuid4().hex, "protocol": PROTOCOL, "agent_id": agent_id,
            "operation": purpose, "stay_ids": [s["stay_id"] for s in states], "batch_size": len(states),
            "content_mode": "binary" if binary else ("latent" if latent else "text"),
            "generation": None if binary or latent else generation,
            "latent_steps": steps if latent else 0, "input_truncated": False}
        try:
            self._append(self.calls_path, {**context, "status": "started", "prompts": prompts})
            for state, prompt in zip(states, prompts):
                self.event(state, "model_call_started", agent_id, operation=purpose, call_id=context["call_id"], prompt=prompt)
            stores = [s["latent_messages"] for s in states]
            if binary:
                outputs, counts = self.backend.binary(prompts, stores)
            elif latent:
                vectors, counts = self.backend.latent(prompts, stores, steps)
                outputs = [self._register(s, agent_id, purpose, value) for s, value in zip(states, vectors)]
                if purpose == "execute_answer":
                    outputs = [json.dumps({"answer": marker, "answerable": None}) for marker in outputs]
            else:
                outputs, counts = self.backend.text(prompts, stores, generation)
            if len(outputs) != len(states):
                raise RuntimeError("Frozen backend returned an incorrect batch size.")
            context.update(seconds=time.perf_counter() - started, inputs=counts,
                padded_input_tokens=max(c["input_tokens"] for c in counts))
            self._append(self.calls_path, {**context, "status": "completed", "outputs": outputs})
            for state, value in zip(states, outputs):
                self.event(state, "model_call_completed", agent_id, operation=purpose, call_id=context["call_id"], output=value)
            return outputs
        except Exception as error:
            context.update(error_type=type(error).__name__, error=str(error), out_of_memory=is_oom_error(error),
                           seconds=time.perf_counter() - started)
            error.call_context = self._safe(context)
            try:
                self._append(self.calls_path, {**context, "status": "failed"})
                for state in states:
                    self.event(state, "model_call_failed", agent_id, error_type=type(error).__name__, error=str(error),
                               operation=purpose, call_id=context["call_id"])
            except Exception as logging_error:
                print(f"Could not finish frozen baseline failure logging: {logging_error}", file=sys.stderr)
            raise
