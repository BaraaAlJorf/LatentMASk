"""Card-driven, supervised vector communication among frozen Qwen agents.

No sampled masks, token selection or generated strings lie on the training
path. The learned quantities are continuous contributions, not binary tools.
All message operations share each agent's one VLM pass per depth level.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from data_utils import EHR_VARIABLES, LABEL_KEYS, PROBABILITY_KEYS, evidence_pieces, evidence_permissions, get_modality_view

PROTOCOL = "latent_information_flow_v1"
ACTIONS = ("query", "answer", "summarize", "delegate")
TASKS = {"mortality": "Does this patient die in the hospital?",
         "los": "Will this patient's length of stay in the ICU exceed 7 days?",
         "mortality24": "Will this patient die during this ICU stay?",
         "aki": "Does this prediction hour fall within six hours of acute kidney injury onset?",
         "sepsis": "Does this prediction hour fall within six hours of sepsis onset?"}
DEFAULTS = {"hidden_size": 128, "evidence_slots": 32, "message_slots": 4,
    "max_depth": None, "data_penalty": 0.0001, "overlap_penalty": 0.001,
    "communication_penalty": 0.0001, "balance_penalty": 0.001,
    "decode_stays": 2, "save_vectors": False}
# Optional fields are not inserted into old cards, preserving checkpoint signatures.
VARIANT_FIELDS = {"variant", "evidence_encoding", "objective", "private_memory", "continuous_tools", "masks"}
TRAIN_FIELDS = {"learning_rate", "epochs", "early_stopping_patience", "batch_size",
    "inference_batch_size", "gradient_accumulation_steps", "weight_decay",
    "warmup_ratio", "max_grad_norm", "lr_scheduler", "optimizer",
    "num_train_samples", "num_val_samples", "train_complete_cases_only",
    "selection_metric", "gradient_checkpointing"}


def _fields(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Unknown {name} fields: {set(value) - set(allowed) if isinstance(value, dict) else value}")


def validate_latent_card(card, args):
    card = deepcopy(card)
    _fields(card, {"schema_version", "name", "description", "execution_mode",
        "agents", "edges", "aggregation", "latent", "training", "provenance"}, "latent card")
    if card.get("schema_version", 3) != 3 or not card.get("name"):
        raise ValueError("Latent cards require schema_version=3 and a name.")
    card["schema_version"] = 3
    if card.get("aggregation", "weighted_mean") != "weighted_mean":
        raise ValueError("Latent cards use aggregation=weighted_mean.")
    card["aggregation"] = "weighted_mean"
    agents = card.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError("Declare at least one latent agent.")
    ids = []
    for agent in agents:
        _fields(agent, {"id", "tools", "data_access", "memory_access",
                       "missingness_access", "system_access"}, "latent agent")
        key = agent.get("id")
        if not isinstance(key, str) or not key.strip() or key != key.strip() or key in ids:
            raise ValueError("Latent agent IDs must be unique nonempty strings.")
        ids.append(key)
        tools = agent.get("tools", [])
        if not isinstance(tools, list) or len(set(tools)) != len(tools) or set(tools) - set((*ACTIONS, "predict")):
            raise ValueError("Latent operations are query, answer, summarize, delegate and predict.")
        private_memory = card.get("latent", {}).get("private_memory", True)
        if not isinstance(private_memory, bool) or agent.get("memory_access", private_memory) is not private_memory:
            raise ValueError("Agent memory_access must match latent.private_memory.")
        agent["memory_access"] = private_memory
        agent.setdefault("missingness_access", True)
        agent.setdefault("system_access", "local")
        if not isinstance(agent["missingness_access"], bool) or agent["system_access"] not in {"local", "full"}:
            raise ValueError("Invalid latent agent context settings.")
        access = agent.setdefault("data_access", {})
        if not isinstance(access, dict) or set(access) - set(args.modalities):
            raise ValueError("Agent data_access must use enabled modalities.")
        dummy = {"available_modalities": [], "ehr_data": {"variables": [], "rows": []},
            "ehr_settings": {"method": "log", "max_hours": None, "max_lines": None},
            "radiology_report_text": "", "patient_summary_text": ""}
        if getattr(args, "dataset", "mimic") == "critical_mm":
            dummy.update(source_kind="critical_mm", diagnoses=[])
            dummy["ehr_data"].update(source_kind="critical_mm", static={}, catalog=[])
        for modality, partition in access.items():
            get_modality_view(dummy, modality, partition)
    if not any("predict" in agent["tools"] for agent in agents):
        raise ValueError("At least one agent must be eligible to predict.")
    edges = card.setdefault("edges", [[a, b] for a in ids for b in ids if a != b])
    seen = set()
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or edge[0] not in ids or edge[1] not in ids or edge[0] == edge[1] or tuple(edge) in seen:
            raise ValueError("Edges must be unique directed pairs of distinct agent IDs.")
        seen.add(tuple(edge))
    config = card.setdefault("latent", {})
    _fields(config, set(DEFAULTS) | VARIANT_FIELDS, "latent configuration")
    mask_only = config.get("variant") in {"dynamic_masks", "static_masks"}
    defaults = {**DEFAULTS}
    if mask_only:
        if "evidence_slots" in config or "message_slots" in config:
            raise ValueError("Mask-only cards have no evidence_slots or message_slots.")
        defaults.pop("evidence_slots")
        defaults.pop("message_slots")
        defaults.update(decode_stays=0, evidence_encoding="native")
    config = {**defaults, **config}
    if config["max_depth"] is None:
        config["max_depth"] = args.max_query_edges
    for name in (("hidden_size",) if mask_only else ("hidden_size", "evidence_slots", "message_slots")):
        if isinstance(config[name], bool) or not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"latent.{name} must be a positive integer.")
    if isinstance(config["max_depth"], bool) or not isinstance(config["max_depth"], int) or config["max_depth"] < 0:
        raise ValueError("max_depth must be a nonnegative number of communication hops.")
    if isinstance(config["decode_stays"], bool) or not isinstance(config["decode_stays"], int) or config["decode_stays"] < 0:
        raise ValueError("decode_stays must be nonnegative.")
    for name in ("data_penalty", "overlap_penalty", "communication_penalty", "balance_penalty"):
        if isinstance(config[name], bool) or not isinstance(config[name], (int, float)) or not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"latent.{name} must be finite and nonnegative.")
    if not isinstance(config["save_vectors"], bool):
        raise ValueError("save_vectors must be boolean.")
    if args.ehr_serialization != "log":
        raise ValueError("Granular latent EHR evidence requires --ehr_serialization log.")
    if config.get("variant", "continuous_tools") not in {"continuous_tools", "dynamic_masks", "static_masks"}:
        raise ValueError("Unknown latent variant.")
    if config.get("evidence_encoding", "joint") not in {"joint", "unimodal", "native"}:
        raise ValueError("Unknown evidence encoding.")
    for name in ("private_memory", "continuous_tools"):
        if name in config and not isinstance(config[name], bool):
            raise ValueError(f"latent.{name} must be boolean.")
    if "masks" in config:
        _fields(config["masks"], {"data", "tool", "communication", "prediction"}, "mask switches")
        if any(not isinstance(value, bool) for value in config["masks"].values()):
            raise ValueError("Mask switches must be boolean.")
    if mask_only and ("masks" in config or "continuous_tools" in config):
        raise ValueError("Tool ablations apply to the original continuous-tool variant.")
    if "objective" in config and config["objective"] != "cross_entropy":
        raise ValueError("The new objective must be cross_entropy.")
    if config.get("objective") == "cross_entropy" and any(config[k] for k in
            ("data_penalty", "overlap_penalty", "communication_penalty", "balance_penalty")):
        raise ValueError("CE-only cards must set all four penalties to zero.")
    if not mask_only and config.get("evidence_encoding") == "native":
        raise ValueError("Native input chunks are for mask-only variants.")
    if mask_only:
        if config["evidence_encoding"] != "native":
            raise ValueError("Mask-only data uses native embeddings.")
        if any(set(agent["tools"]) != {"summarize", "predict"} for agent in agents):
            raise ValueError("Mask-only agents use summarize and predict; no discrete tool selection is performed.")
        if config.get("objective") != "cross_entropy":
            raise ValueError("Mask-only runs require objective=cross_entropy.")
        if config["decode_stays"] or config["save_vectors"]:
            raise ValueError("Mask-only runs record mask statistics, without nearest-token rendering or vector dumps.")
    card["latent"] = config
    _fields(card.setdefault("training", {}), TRAIN_FIELDS, "card training")
    return card


def card_signature(card):
    value = deepcopy(card)
    for key in ("name", "description", "training", "provenance"):
        value.pop(key, None)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sparse_weights(scores):
    """Simplex projection: exact zeros, sum one, piecewise differentiable."""
    sorted_scores = scores.sort(dim=-1, descending=True).values
    cumulative = sorted_scores.cumsum(-1)
    k = torch.arange(1, scores.shape[-1] + 1, device=scores.device, dtype=scores.dtype)
    support = 1 + k * sorted_scores > cumulative
    size = support.sum(-1, keepdim=True).clamp_min(1)
    tau = (cumulative.gather(-1, size - 1) - 1) / size.to(scores.dtype)
    return (scores - tau).clamp_min(0)


class InformationBlocks(nn.Module):
    def __init__(self, width, card, scale=0.02):
        super().__init__()
        self.card, self.width, self.scale = card, width, scale
        self.masks = {key: card["latent"].get("masks", {}).get(key, True)
                      for key in ("data", "tool", "communication", "prediction")}
        self.private_memory = card["latent"].get("private_memory", True)
        self.continuous_tools = card["latent"].get("continuous_tools", True)
        n, hidden = len(card["agents"]), card["latent"]["hidden_size"]
        k, m = card["latent"]["evidence_slots"], card["latent"]["message_slots"]
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.Tanh())
        self.to_input = nn.Linear(hidden, width, bias=False)
        nn.init.normal_(self.to_input.weight, std=0.001)
        self.agent_queries = nn.Parameter(torch.randn(n, hidden) * 0.05)
        if self.masks["data"]:
            self.slot_queries = nn.Parameter(torch.randn(n, k, hidden) * 0.05)
        self.readout = nn.Parameter(torch.randn(n, m, width) * scale)
        if self.masks["data"]:
            self.data_head = nn.Linear(hidden, 1)
        if self.masks["communication"]:
            self.receiver = nn.Linear(hidden, hidden, bias=False)
            self.edge_head = nn.Linear(hidden, 1)
        if self.continuous_tools and self.masks["tool"]:
            self.action_head = nn.Linear(hidden, len(ACTIONS))
        if self.masks["prediction"]:
            self.predictor_head = nn.Linear(hidden, 1)
        if self.private_memory and "private_memory" not in card["latent"]:
            self.memory_head = nn.Linear(hidden, 1)
        if self.continuous_tools:
            self.operation_embeddings = nn.Parameter(torch.randn(len(ACTIONS), hidden) * 0.05)
            self.message_head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        # Explicit new memory comparisons initialize all shared modules first.
        # Legacy cards retain the original parameter/optimizer ordering.
        if self.private_memory and "private_memory" in card["latent"]:
            self.memory_head = nn.Linear(hidden, 1)
        by_id = {a["id"]: i for i, a in enumerate(card["agents"])}
        edge_allowed = torch.zeros(n, n, dtype=torch.bool)
        for source, target in card["edges"]:
            edge_allowed[by_id[source], by_id[target]] = True
        self.register_buffer("edge_allowed", edge_allowed)
        self.register_buffer("action_allowed", torch.tensor([
            [action in a["tools"] for action in ACTIONS] for a in card["agents"]]))
        self.register_buffer("predictor_allowed", torch.tensor(["predict" in a["tools"] for a in card["agents"]]))

    def input_vectors(self, values):
        norm = F.layer_norm(values.float(), (self.width,))
        return self.scale * (norm + self.to_input(self.project(norm)))

    def views(self, features, eligibility):
        keys = self.project(features)
        context = keys.mean(0)
        if self.masks["data"]:
            joint = torch.tanh(keys[None] + self.agent_queries[:, None] + context)
            gates = self.data_head(joint).squeeze(-1).sigmoid() * eligibility
            scores = torch.einsum("akh,nh->akn", self.slot_queries, keys) / math.sqrt(keys.shape[-1])
            scores = scores + gates.clamp_min(1e-12).log()[:, None]
            scores = scores.masked_fill(~eligibility[:, None].bool(), -1e9)
            # An explicit zero-valued null source permits every real piece to be omitted.
            scores = torch.cat([scores, torch.zeros_like(scores[..., :1])], -1)
            attention = scores.softmax(-1)[..., :-1]
        else:
            # Remove both learned source gates and learned slot attention. Every
            # eligible source has equal weight, with the same fixed slot budget.
            gates = eligibility
            amount = eligibility.sum(-1, keepdim=True).clamp_min(1)
            attention = (eligibility / amount)[:, None].expand(-1, self.card["latent"]["evidence_slots"], -1)
        result = torch.einsum("akn,nd->akd", attention, self.input_vectors(features))
        eligible = eligibility.sum().clamp_min(1)
        data_cost = gates.sum() / eligible
        overlap = (gates.sum(0) - 1).clamp_min(0).mean()
        loads = attention.sum((1, 2))[eligibility.bool().any(-1)]
        balance = ((loads - loads.mean()) / max(1, result.shape[1])).square().mean() if len(loads) > 1 else gates.sum() * 0
        return result, context, gates, attention.mean(1), {"data": data_cost,
            "overlap": overlap, "balance": balance}

    def controls(self, states, contexts):
        keys = self.project(states).mean(-2) + self.agent_queries[None]
        mixed = torch.tanh(keys + contexts[:, None])
        if self.continuous_tools and self.masks["tool"]:
            actions = self.action_head(mixed).sigmoid() * self.action_allowed
        else:
            actions = torch.ones((*mixed.shape[:-1], len(ACTIONS)), device=mixed.device) * self.action_allowed
        if self.masks["communication"]:
            edge_keys = torch.tanh(keys[:, :, None] + self.receiver(keys)[:, None, :] + contexts[:, None, None])
            edges = self.edge_head(edge_keys).squeeze(-1).sigmoid() * self.edge_allowed
        else:
            edges = self.edge_allowed[None].expand(states.shape[0], -1, -1).float()
        if self.masks["prediction"]:
            logits = self.predictor_head(mixed).squeeze(-1).masked_fill(~self.predictor_allowed, -1e9)
            predictions = sparse_weights(logits)
            predictions = predictions / predictions.sum(-1, keepdim=True).clamp_min(1e-8)
        else:
            predictions = self.predictor_allowed.float()[None].expand(states.shape[0], -1)
            predictions = predictions / predictions.sum(-1, keepdim=True)
        memory = self.memory_head(mixed).sigmoid()[..., None] if self.private_memory else None
        return actions, edges, predictions, memory

    def payload(self, states, operation, additional=None):
        keys = self.project(states)
        if additional is not None:
            keys = keys + self.project(additional)
        keys = self.message_head(keys + self.operation_embeddings[ACTIONS.index(operation)])
        return self.scale * (F.layer_norm(states.float(), (self.width,)) + self.to_input(keys))


class LatentArchitecture:
    def __init__(self, args, model, processor, system_card, bridge=None):
        from backbones import VectorBackbone
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_latent_card(system_card, args)
        self.config = self.system_card["latent"]
        self.bridge = bridge or VectorBackbone(model, processor, args.gradient_checkpointing)
        self.agents = self.system_card["agents"]
        self.ids = [a["id"] for a in self.agents]
        self.blocks = InformationBlocks(self.bridge.width, self.system_card).to(self.bridge.device)
        self.training = False
        self.cache_dir = Path(args.latent_cache_dir or Path(args.output_dir) / "feature_cache")
        if args.dataset != "critical_mm":
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir = Path(args.output_dir)
        self.decoded_stays = set()
        self.checkpoint_metadata = None
        if getattr(args, "latent_checkpoint", None) and args.mode == "inference":
            from training import read_checkpoint
            saved = read_checkpoint(args.latent_checkpoint)
            check_native_checkpoint(saved, args)
            if saved["card_signature"] != card_signature(self.system_card):
                raise ValueError("Checkpoint architecture differs from the supplied latent card.")
            if saved["backbone"] != self.bridge.provenance():
                raise ValueError("Checkpoint backbone/version differs from this frozen feature backend.")
            self.blocks.load_state_dict(saved["blocks"])
            self.checkpoint_metadata = saved["metadata"]

    def train(self, mode=True):
        self.training = bool(mode)
        self.blocks.train(mode)
        self.model.eval()
        return self

    def eval(self):
        return self.train(False)

    def set_trace_phase(self, name):
        self.trace_dir = Path(self.args.output_dir) / name
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.decoded_stays.clear()

    def _event(self, kind, **fields):
        path = Path(getattr(self.args, "model_calls_path", Path(self.args.output_dir) / "model_calls.jsonl"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n")

    def features(self, patient):
        patient = {k: v for k, v in patient.items() if k not in {"labels", "label", "ground_truth"}}
        pieces = evidence_pieces(patient)
        if patient.get("source_kind") == "critical_mm":
            # Native data and frozen features are never copied to persistent caches.
            value = (self.bridge.encode_unimodal_evidence(patient, pieces)
                     if self.config.get("evidence_encoding") == "unimodal"
                     else self.bridge.encode_evidence(patient, pieces))
            value["cache_key"] = "native_in_memory:" + str(patient["sample_id"])
            return value, evidence_permissions(patient, value["pieces"], self.agents)
        image = patient.get("pil_image")
        identity = {"backbone": self.bridge.provenance(), "pieces": pieces,
            "image": hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None,
            "image_size": list(image.size) if image is not None else None,
            "image_processor": self.processor.image_processor.to_dict() if hasattr(self.processor, "image_processor") else None}
        if self.config.get("evidence_encoding") == "unimodal":
            identity["evidence_encoding"] = "separate_modality_contexts_v1"
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.pt"
        if path.exists():
            value = torch.load(path, map_location="cpu", weights_only=True)
            if value.get("cache_key") != key or value["features"].shape != (len(value["pieces"]), self.bridge.width):
                raise ValueError(f"Invalid feature cache: {path}")
        else:
            self._event("latent_evidence", status="started", stay_id=str(patient["stay_id"]),
                        source_pieces=len(pieces), input_truncated=False)
            try:
                value = (self.bridge.encode_unimodal_evidence(patient, pieces)
                         if self.config.get("evidence_encoding") == "unimodal"
                         else self.bridge.encode_evidence(patient, pieces))
            except Exception as error:
                self._event("latent_evidence", status="failed", stay_id=str(patient["stay_id"]),
                    error_type=type(error).__name__, error=str(error), input_truncated=False)
                raise
            value["cache_key"] = key
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{uuid4().hex}.tmp")
            torch.save(value, temporary)
            os.replace(temporary, path)
            self._event("latent_evidence", status="completed", stay_id=str(patient["stay_id"]),
                input_tokens=value["input_tokens"], pieces=len(value["pieces"]),
                seconds=value["encoding_seconds"], input_truncated=False)
        eligible = evidence_permissions(patient, value["pieces"], self.agents)
        return value, eligible

    def prepare_cache(self, loaders):
        self.eval()
        counts = {}
        for name, loader in loaders.items():
            count = 0
            for batch in tqdm(loader, desc=f"Cache {name}", unit="batch"):
                for patient in batch:
                    self.features(patient)
                    count += 1
            counts[name] = count
        return counts

    def forward_batch(self, patients, record=True):
        started = time.perf_counter()
        device = self.bridge.device
        clean = [{k: v for k, v in p.items() if k not in {"labels", "label", "ground_truth"}} for p in patients]
        cache = [self.features(patient) for patient in clean]
        prepared = [self.blocks.views(value["features"].to(device=device, dtype=torch.float32),
            torch.tensor(eligible, device=device, dtype=torch.float32)) for value, eligible in cache]
        views = torch.stack([v[0] for v in prepared])
        contexts = torch.stack([v[1] for v in prepared])
        batch, n, _, width = views.shape
        slots = self.config["message_slots"]
        memory = views.new_zeros(batch, n, slots if self.blocks.private_memory else 0, width)
        pending = views.new_zeros(batch, n, n, slots, width)  # sender, recipient
        strength = views.new_zeros(batch, n, n)
        replies = pending.clone()
        summaries = pending.clone()
        if record and self.args.dataset == "critical_mm":
            # Keep every interaction step, without repeating an input catalog
            # and thousands of individual source weights in every hourly row.
            def stats(values):
                values = values.detach().float()
                return {"count": values.numel(), "mean": float(values.mean()),
                        "min": float(values.min()), "max": float(values.max())}
            traces = [[{"kind": "latent_evidence", "protocol": PROTOCOL,
                "sample_id": patient["sample_id"], "input_window": patient["input_window"],
                "source_counts": {mod: sum(p["modality"] == mod for p in value["pieces"]) for mod in ("ehr", "dx")},
                "data_access": {agent["id"]: agent["data_access"] for agent in self.agents},
                "data_gate_statistics": {name: stats(item[2][i]) for i, name in enumerate(self.ids)},
                "contextual_features": True, "input_truncated": False}]
                for patient, (value, _), item in zip(clean, cache, prepared)]
        else:
            traces = [[{"kind": "latent_evidence", "protocol": PROTOCOL,
                "feature_cache_key": value["cache_key"], "pieces": value["pieces"],
                "data_gates": item[2].detach().cpu().tolist(),
                "effective_source_weights": item[3].detach().cpu().tolist(),
                "contextual_features": True, "input_truncated": False}]
                for (value, _), item in zip(cache, prepared)] if record else None
        snapshots = []
        regularizers = {name: torch.stack([v[4][name] for v in prepared]).mean()
                        for name in ("data", "overlap", "balance")}
        communication_cost = []
        # Depth 0 reads initial evidence; each later level permits one more hop.
        for depth in range(self.config["max_depth"] + 1):
            incoming = (pending * strength[..., None, None]).transpose(1, 2).flatten(2, 3)
            incoming_replies = replies.transpose(1, 2).flatten(2, 3)
            if not self.blocks.continuous_tools:
                incoming = views.new_zeros(batch, n, 0, width)
                incoming_replies = views.new_zeros(batch, n, 0, width)
            incoming_summaries = summaries.transpose(1, 2).flatten(2, 3)
            availability = []
            for patient_index, patient in enumerate(clean):
                for agent in self.agents:
                    text = "Available modalities: " + ", ".join(patient["available_modalities"]) if agent["missingness_access"] else ""
                    if agent["missingness_access"] and patient.get("source_kind") != "critical_mm":
                        observed = {str(piece.get("variable", "")).casefold() for piece in cache[patient_index][0]["pieces"]
                                    if piece["modality"] == "ehr"}
                        text += "\nEHR catalog: 17 possible measurements. Unobserved in the source record: " + ", ".join(
                            name for name in EHR_VARIABLES if name.casefold() not in observed)
                    if patient.get("source_kind") == "critical_mm":
                        table = patient["ehr_data"]
                        observed = {p.get("canonical_variable", p.get("variable")) for p in cache[patient_index][0]["pieces"] if p["modality"] == "ehr"}
                        if agent["missingness_access"]:
                            text += "\nNative EHR catalog: " + ", ".join(table["canonical_variables"]) + ". Unobserved in this window: " + ", ".join(
                                key for key in table["canonical_variables"] if key not in observed)
                        if agent["missingness_access"]:
                            text += "\nMissing static variables: " + ", ".join(key for key, value in table.get("static", {}).items() if value is None)
                        text += f"\nPrediction hour: {patient['prediction_hour']}. Allowed window: {patient['input_window']}."
                    text += f"\nCommunication depth {depth} of {self.config['max_depth']}."
                    if agent["system_access"] == "full":
                        text += "\nSystem: " + json.dumps({"agents": [{"id": a["id"], "tools": a["tools"],
                            "data_access": a["data_access"]} for a in self.agents], "edges": self.system_card["edges"]})
                    availability.append(text)
            pass_started = time.perf_counter()
            self._event("latent_agent_update", status="started", depth=depth,
                batch_size=batch * n, stay_ids=[str(p["stay_id"]) for p in clean],
                sample_ids=[str(p.get("sample_id", p["stay_id"])) for p in clean])
            try:
                states, log_probs = self.bridge.reason(views.flatten(0, 1), memory.flatten(0, 1),
                    incoming.flatten(0, 1), incoming_replies.flatten(0, 1),
                    incoming_summaries.flatten(0, 1),
                    self.blocks.readout[None].expand(batch, -1, -1, -1).flatten(0, 1),
                    TASKS[self.args.task], availability,
                    **({"generic_messages": True} if not self.blocks.continuous_tools else {}))
            except Exception as error:
                self._event("latent_agent_update", status="failed", depth=depth,
                    stay_ids=[str(p["stay_id"]) for p in clean],
                    sample_ids=[str(p.get("sample_id", p["stay_id"])) for p in clean], error=str(error),
                    error_type=type(error).__name__, input_truncated=False)
                raise
            states, log_probs = states.reshape(batch, n, slots, width), log_probs.reshape(batch, n, 2)
            actions, edges, predictor_weights, retain = self.blocks.controls(states, contexts)
            if self.blocks.continuous_tools:
                query = self.blocks.payload(states, "query")
                summary = self.blocks.payload(states, "summarize")
                received = (pending * strength[..., None, None]).sum(1) / strength.sum(1).clamp_min(1)[..., None, None]
                delegate = self.blocks.payload(states, "delegate", received)
                answer = self.blocks.payload(states[:, None].expand(-1, n, -1, -1, -1), "answer", pending)
                query_mass = edges * actions[..., 0, None]
                delegate_mass = edges * actions[..., 3, None] * (1 - torch.exp(-strength.sum(1)))[..., None]
                answer_mass = strength * actions[:, None, :, 1] * edges.transpose(1, 2)
                replies = (answer * answer_mass[..., None, None]).transpose(1, 2)
                summaries = summary[:, :, None] * (edges * actions[..., 2, None])[..., None, None]
                remaining = strength * (1 - actions[:, None, :, 1])
                total_mass = remaining + query_mass + delegate_mass
                pending = (pending * remaining[..., None, None] + query[:, :, None] * query_mass[..., None, None]
                    + delegate[:, :, None] * delegate_mass[..., None, None]) / total_mass.clamp_min(1e-8)[..., None, None]
                strength = total_mass.clamp_max(1)
                communication_cost.append((query_mass.sum() + delegate_mass.sum() + answer_mass.sum()
                    + (edges * actions[..., 2, None]).sum()) / max(1, batch * n * (n - 1) * 4))
            else:
                generic = self.blocks.input_vectors(states)
                summaries = generic[:, :, None] * edges[..., None, None]
                query_mass, delegate_mass, answer_mass = torch.zeros_like(edges), torch.zeros_like(edges), torch.zeros_like(edges)
                communication_cost.append(edges.mean())
            if self.blocks.private_memory:
                memory = retain * memory + (1 - retain) * self.blocks.input_vectors(states)
            if record:
                for index in range(batch):
                    traces[index].append({"kind": "latent_agent_update", "depth": depth,
                        "actions": ({agent: dict(zip(ACTIONS, actions[index, a].detach().cpu().tolist())) for a, agent in enumerate(self.ids)}
                                    if self.blocks.continuous_tools else {}),
                        "continuous_tools": self.blocks.continuous_tools, "private_memory": self.blocks.private_memory,
                        "connection_weights": edges[index].detach().cpu().tolist(),
                        "request_strengths": query_mass[index].detach().cpu().tolist(),
                        "reply_strengths": answer_mass[index].transpose(0, 1).detach().cpu().tolist(),
                        "delegation_strengths": delegate_mass[index].detach().cpu().tolist(),
                        "prediction_weights": dict(zip(self.ids, predictor_weights[index].detach().cpu().tolist())),
                        "agent_probabilities": dict(zip(self.ids, log_probs[index, :, 1].exp().detach().cpu().tolist()))})
                if self.config["save_vectors"]:
                    snapshots.append({"depth": depth, "states": states.detach().cpu().half(),
                        "memory": memory.detach().cpu().half(), "pending_requests": pending.detach().cpu().half(),
                        "request_strengths": strength.detach().cpu(), "replies": replies.detach().cpu().half(),
                        "summaries": summaries.detach().cpu().half()})
            self._event("latent_agent_update", status="completed", depth=depth,
                batch_size=batch * n, seconds=time.perf_counter() - pass_started,
                input_truncated=False, gradient_enabled=torch.is_grad_enabled())
        zero_weight = predictor_weights == 0
        log_weight = predictor_weights.masked_fill(zero_weight, 1).log().masked_fill(zero_weight, -torch.inf)
        final_log_probs = F.log_softmax(torch.logsumexp(log_probs + log_weight[..., None], 1), -1)
        probability = final_log_probs[..., 1].exp()
        if not torch.isfinite(final_log_probs).all() or not torch.isfinite(probability).all():
            raise RuntimeError("Nonfinite latent prediction. No fallback probabilities were written.")
        regularizers["communication"] = torch.stack(communication_cost).mean()
        penalty = sum(regularizers[name] * self.config[f"{name}_penalty"] for name in regularizers)
        rows = []
        if record:
            for index, patient in enumerate(clean):
                p = float(probability[index].detach())
                values = {name: float(log_probs[index, i, 1].exp().detach()) for i, name in enumerate(self.ids)
                          if self.blocks.predictor_allowed[i]}
                weights = {name: float(predictor_weights[index, i].detach()) for i, name in enumerate(self.ids)
                           if self.blocks.predictor_allowed[i]}
                traces[index].append({"kind": "latent_prediction", "probability": p,
                    "predictor_weights": weights, "aggregation": "weighted_mean"})
                stay = str(patient["stay_id"])
                if not self.training and stay not in self.decoded_stays and len(self.decoded_stays) < self.config["decode_stays"]:
                    with torch.no_grad():
                        traces[index].append({"kind": "nearest_token_readout",
                            "interpretation": "Nearest-token projection; not the actual text or a faithful explanation.",
                            "agents": {name: {"evidence": self.bridge.nearest_tokens(views[index, i]),
                                "state": self.bridge.nearest_tokens(self.blocks.input_vectors(states[index, i]))}
                                for i, name in enumerate(self.ids)}})
                    self.decoded_stays.add(stay)
                if snapshots:
                    directory = self.trace_dir / "vectors"
                    directory.mkdir(parents=True, exist_ok=True)
                    identifier = hashlib.sha256(stay.encode()).hexdigest()[:20]
                    path = directory / f"{identifier}.pt"
                    torch.save({"stay_id": stay, "views": views[index].detach().cpu().half(),
                        "depths": [{key: (value[index] if isinstance(value, torch.Tensor) else value)
                            for key, value in frame.items()} for frame in snapshots]}, path)
                    traces[index].append({"kind": "vector_trace_saved", "path": str(path)})
                label_key = LABEL_KEYS[self.args.task]
                probability_key = PROBABILITY_KEYS[self.args.task]
                rows.append({"stay_id": stay, "subject_id": patient.get("subject_id"),
                    **({"sample_id": patient["sample_id"], "prediction_hour": patient["prediction_hour"]} if "sample_id" in patient else {}),
                    "task": self.args.task, "prediction_available": True, "prediction_failure": None,
                    "predictions": {label_key: int(p >= 0.5), probability_key: p},
                    "agent_probabilities": values, "predictor_ids": list(values), "predictor_weights": weights,
                    "aggregation": "weighted_mean", "execution_mode": "latent", "protocol": PROTOCOL,
                    "omitted_agents": [], "total_tool_actions": 0,
                    "latent_agent_updates": n * (self.config["max_depth"] + 1),
                    "stop_reason": "communication_depth_limit", "pending_queries": [],
                    "traces": traces[index], "available_modalities": patient["available_modalities"],
                    "complete_case": patient["complete_case"], "ehr_truncated": patient.get("ehr_truncated", False)})
        return {"probabilities": probability, "log_probabilities": final_log_probs,
                "regularization": penalty, "regularizers": regularizers, "results": rows,
                "seconds": time.perf_counter() - started}

    def predict_batch(self, batch):
        return self.forward_batch(batch)["results"]


class EvidenceAndEdgeMasks(nn.Module):
    """Chunk scalars, edge coordinate masks, and scalar prediction weights.

    No module generates replacement content vectors. Static banks are sized
    from full train/val maxima, not from padded positions of an arbitrary batch.
    """
    def __init__(self, width, card, data_capacity, message_capacity):
        super().__init__()
        self.static = card["latent"]["variant"] == "static_masks"
        self.data_capacity, self.message_capacity = data_capacity, message_capacity
        n, hidden = len(card["agents"]), card["latent"]["hidden_size"]
        by_id = {a["id"]: i for i, a in enumerate(card["agents"])}
        self.edges = [(by_id[a], by_id[b]) for a, b in card["edges"]]
        self.register_buffer("predictor_allowed", torch.tensor([
            "predict" in a["tools"] for a in card["agents"]]))
        if self.static:
            self.data_logits = nn.Parameter(torch.zeros(n, data_capacity))
            self.edge_logits = nn.Parameter(torch.zeros(len(self.edges), message_capacity, width))
            self.prediction_logits = nn.Parameter(torch.zeros(n))
        else:
            def network(outputs=1):
                return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                     nn.Tanh(), nn.Linear(hidden, outputs))
            self.data_networks = nn.ModuleList([network() for _ in range(n)])
            self.edge_networks = nn.ModuleList([network(width) for _ in self.edges])
            self.prediction_networks = nn.ModuleList([network() for _ in range(n)])

    def _check(self, length, capacity):
        if length > capacity:
            raise RuntimeError(f"Mask needs {length} positions; training/validation capacity is {capacity}. No resizing or truncation applied.")

    def data_weights(self, chunk_means):
        self._check(len(chunk_means), self.data_capacity)
        if self.static:
            return self.data_logits[:, :len(chunk_means)].sigmoid()
        values = chunk_means.float()
        if len(values):
            values = values + values.mean(0)
        return torch.stack([net(values).squeeze(-1).sigmoid()
                            for net in self.data_networks])

    def communication_weights(self, states):
        gates = {}
        for edge_index, (sender, receiver) in enumerate(self.edges):
            values = states[sender]
            self._check(len(values), self.message_capacity)
            if self.static:
                weight = self.edge_logits[edge_index, :len(values)].sigmoid()
            else:
                # Every full token state enters the MLP. The mean supplies global
                # context to the scalar at each position, without replacing content.
                net = self.edge_networks[edge_index]
                weight = net(values.float() + values.float().mean(0)).sigmoid()
            gates[(sender, receiver)] = weight
        return gates

    def prediction_weights(self, states):
        if self.static:
            weights = self.prediction_logits.sigmoid()
        else:
            weights = torch.stack([net(state.float().mean(0)).squeeze().sigmoid()
                for net, state in zip(self.prediction_networks, states)])
        weights = weights * self.predictor_allowed
        total = weights.sum()
        if not bool(torch.isfinite(total)) or float(total.detach()) <= 0:
            raise RuntimeError("Prediction masks have no finite positive weight.")
        return weights / total


class MaskArchitecture(LatentArchitecture):
    """Native chunks -> chunk masks -> full hidden sequences -> coordinate edge masks.

    max_depth counts communication hops. There are max_depth report passes and
    one final prediction pass. Each report sends all token states. The previous
    complete local state is private memory. No text is generated between passes.
    """
    def __init__(self, args, model, processor, system_card):
        from backbones import VectorBackbone
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_latent_card(system_card, args)
        self.config = self.system_card["latent"]
        self.bridge = VectorBackbone(model, processor, args.gradient_checkpointing)
        self.agents = self.system_card["agents"]
        self.ids = [a["id"] for a in self.agents]
        capacity = self.bridge.context_limit
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Mask banks require a finite max_position_embeddings in Qwen's config.")
        self.edge_indices = [(self.ids.index(a), self.ids.index(b)) for a, b in self.system_card["edges"]]
        self.blocks = None
        if self.config["variant"] == "dynamic_masks":
            self.blocks = EvidenceAndEdgeMasks(self.bridge.width, self.system_card, capacity, capacity).to(self.bridge.device)
        self.training = False
        self.trace_dir = Path(args.output_dir)
        self.cache_dir = Path(args.latent_cache_dir or Path(args.output_dir) / "feature_cache")
        self.decoded_stays = set()
        self.checkpoint_metadata = None
        if getattr(args, "latent_checkpoint", None) and args.mode == "inference":
            from training import read_checkpoint
            saved = read_checkpoint(args.latent_checkpoint)
            check_native_checkpoint(saved, args)
            if saved["card_signature"] != card_signature(self.system_card):
                raise ValueError("Checkpoint and mask card differ.")
            if saved["backbone"] != self.bridge.provenance():
                raise ValueError("Checkpoint and backbone differ.")
            if self.blocks is None:
                self._initialize_static(saved["blocks"]["data_logits"].shape[1],
                                        saved["blocks"]["edge_logits"].shape[1])
            self.blocks.load_state_dict(saved["blocks"], strict=True)
            self.checkpoint_metadata = saved["metadata"]

    def _initialize_static(self, data_capacity, message_capacity):
        self.blocks = EvidenceAndEdgeMasks(self.bridge.width, self.system_card,
            max(1, data_capacity), max(1, message_capacity)).to(self.bridge.device)

    def _header(self, patient, agent):
        agent_id = agent["id"]
        text = ("<|im_start|>system\nYou are a clinical reasoning agent.\n"
                "Report, summarize and weigh the most relevant findings in the information you receive."
                "<|im_end|>\n<|im_start|>user\n"
                f"Task: {TASKS[self.args.task]}\nPatient evidence:\n")
        if agent.get("missingness_access"):
            text += "Available modalities: " + ", ".join(patient["available_modalities"]) + "\n"
            table = patient.get("ehr_data") or {"variables": [], "rows": []}
            variables = table.get("canonical_variables", table.get("variables", []))
            observed = {name for index, name in enumerate(variables)
                        if any(row["values"][index] for row in table["rows"])}
            text += "Unobserved EHR variables: " + ", ".join(name for name in variables if name not in observed) + "\n"
            if patient.get("source_kind") == "critical_mm":
                text += "Missing static variables: " + ", ".join(key for key, value in table.get("static", {}).items() if value is None) + "\n"
        neighbors = [b for a, b in self.system_card["edges"] if a == agent_id]
        text += f"Agent: {agent_id}. Neighbors: {', '.join(neighbors)}.\n"
        if agent.get("system_access") == "full":
            text += "System: " + json.dumps({"agents": self.agents,
                                           "edges": self.system_card["edges"]}, sort_keys=True) + "\n"
        if patient.get("source_kind") == "critical_mm":
            text += f"Prediction hour: {patient['prediction_hour']}. Allowed window: {patient['input_window']}.\n"
        return text

    def _tail(self, final):
        content = (f"\n{TASKS[self.args.task]} Answer Yes/No." if final else
            "\nReport, summarize and weigh the most relevant findings from the evidence and messages received.")
        return content + "<|im_end|>\n<|im_start|>assistant\n"

    def _parts(self, patient, index, views, memories, inbox, final):
        embed = lambda text: (self.bridge.embed(text), None)
        parts = [embed(self._header(patient, self.agents[index]))] + views[index]
        if memories[index] is not None:
            parts += [embed("\nYour previous state:\n"), (memories[index], None)]
        for sender, message in inbox[index]:
            parts += [embed(f"\nMessage from {self.ids[sender]}:\n"), (message, None)]
        return parts + [embed(self._tail(final))]

    def _lengths(self, patient, chunks):
        eligible = evidence_permissions(patient, [c["piece"] for c in chunks], self.agents)
        totals = [sum(c["tokens"] for c, allowed in zip(chunks, permissions) if allowed) for permissions in eligible]
        return self._sizes_from_totals(patient, totals, len(chunks))

    def _sizes_from_totals(self, patient, totals, chunk_count):
        base = [len(self.bridge.ids(self._header(patient, a))) + amount for a, amount in zip(self.agents, totals)]
        previous = None
        maximum, message_max = 0, 0
        for depth in range(self.config["max_depth"] + 1):
            lengths = [value + len(self.bridge.ids(self._tail(depth == self.config["max_depth"])))
                       for value in base]
            if previous is not None:
                for i in range(len(self.ids)):
                    if self.config.get("private_memory", True):
                        lengths[i] += len(self.bridge.ids("\nYour previous state:\n")) + previous[i]
                    for sender, receiver in self.edge_indices:
                        if receiver == i:
                            lengths[i] += len(self.bridge.ids(f"\nMessage from {self.ids[sender]}:\n")) + previous[sender]
            maximum = max(maximum, *lengths)
            if depth < self.config["max_depth"]:
                message_max = max(message_max, *lengths)
            previous = lengths
        return maximum, chunk_count, message_max

    def prepare_training(self, loaders):
        """Check full train/val sizes before any optimizer work, without LLM passes."""
        if self.args.dataset == "critical_mm":
            return self._prepare_native_sizes(loaders)
        report = {}
        global_chunks, global_message = 1, 1
        for split, loader in loaders.items():
            largest, chunks_max, message_max, largest_stay = 0, 0, 0, None
            for index in tqdm(range(len(loader.dataset)), desc=f"Size check {split}", unit="stay"):
                patient = loader.dataset[index]
                chunks = self.bridge.native_chunks(patient, materialize=False)
                length, count, message_count = self._lengths(patient, chunks)
                if length > largest:
                    largest, largest_stay = length, str(patient["stay_id"])
                chunks_max = max(chunks_max, count)
                message_max = max(message_max, message_count)
                if length > self.bridge.context_limit:
                    raise RuntimeError(f"{split} stay {patient['stay_id']} would require {length} tokens "
                        f"and {count} chunks, with {self.config['max_depth']} full-state communication hops. "
                        f"Qwen limit is {self.bridge.context_limit}. No patient was truncated or dropped. "
                        "Reduce max_depth explicitly in BOTH mask cards before submitting again.")
            report[split] = {"max_context_tokens": largest, "max_chunks": chunks_max,
                             "max_message_tokens": message_max,
                             "largest_stay": largest_stay, "stays": len(loader.dataset)}
            global_chunks = max(global_chunks, chunks_max)
            global_message = max(global_message, message_max)
        if self.config["variant"] == "static_masks":
            parameters = len(self.ids) * global_chunks + len(self.edge_indices) * global_message * self.bridge.width + len(self.ids)
            print(f"Static masks: {global_chunks} chunk positions, {global_message} message positions, "
                  f"{parameters:,} parameters. FP32 parameters/gradients/Adam moments about {parameters * 16 / 2**30:.2f} GiB.", flush=True)
            self._initialize_static(global_chunks, global_message)
        path = Path(self.args.output_dir) / "mask_size_check.json"
        path.write_text(json.dumps({"context_limit": self.bridge.context_limit, "splits": report}, indent=2))
        print(json.dumps({"mask_size_check": report, "context_limit": self.bridge.context_limit}), flush=True)

    def _prepare_native_sizes(self, loaders):
        if self.config["variant"] != "dynamic_masks":
            raise ValueError("The native grid supplies the dynamic mask model A1; static mask training is in the mortality48 grid.")
        print("Native dynamic masks use per-example context checks; no fixed positional mask bank is needed.", flush=True)

    def prepare_cache(self, loaders):
        # Native token embeddings are cheap and are never replaced by the OG cache.
        return {split: len(loader.dataset) for split, loader in loaders.items()}

    @staticmethod
    def _stats(weights):
        value = weights.detach().float()
        return {"count": value.numel(), "mean": float(value.mean()) if value.numel() else None,
                "min": float(value.min()) if value.numel() else None,
                "max": float(value.max()) if value.numel() else None}

    def _patient(self, original, record):
        patient = {k: v for k, v in original.items() if k not in {"labels", "label", "ground_truth"}}
        bridge, n = self.bridge, len(self.ids)
        chunks = bridge.native_chunks(patient)
        planned, _, _ = self._lengths(patient, chunks)
        bridge._check_length(planned)
        eligible = evidence_permissions(patient, [c["piece"] for c in chunks], self.agents)
        if chunks:
            means = torch.stack([c["vectors"].float().mean(0) for c in chunks])
        else:
            means = torch.empty(0, bridge.width, device=bridge.device)
        weights = self.blocks.data_weights(means)
        views = [[(c["vectors"] * weights[i, j], c["positions"])
                  for j, c in enumerate(chunks) if eligible[i][j]] for i in range(n)]
        memories, inbox, traces = [None] * n, [[] for _ in range(n)], []
        for depth in range(self.config["max_depth"] + 1):
            final = depth == self.config["max_depth"]
            self._event("mask_agent_update", status="started", stay_id=str(patient["stay_id"]),
                        depth=depth, sample_id=patient.get("sample_id"), final_prediction=final)
            states = [bridge.full_pass(self._parts(patient, i, views, memories, inbox, final))
                      for i in range(n)]
            if not all(bool(torch.isfinite(state).all()) for state in states):
                raise RuntimeError("Nonfinite mask-only agent state.")
            if record:
                traces.append({"kind": "mask_agent_update", "depth": depth,
                    "tokens_by_agent": {key: len(state) for key, state in zip(self.ids, states)},
                    "final_prediction": final})
            if final:
                break
            edge_weights = self.blocks.communication_weights(states)
            inbox = [[] for _ in range(n)]
            for (sender, receiver), gate in edge_weights.items():
                inbox[receiver].append((sender, states[sender] * gate))
                if record:
                    traces.append({"kind": "masked_full_state_sent", "depth": depth,
                        "source": self.ids[sender], "target": self.ids[receiver],
                        "mask": self._stats(gate)})
            memories = states if self.config.get("private_memory", True) else [None] * n
            self._event("mask_agent_update", status="completed", stay_id=str(patient["stay_id"]), depth=depth)
        log_probs = torch.stack([bridge.binary_log_probs(s[-1]) for s in states])
        prediction_weights = self.blocks.prediction_weights(states)
        log_weights = prediction_weights.clamp_min(1e-30).log().masked_fill(
            ~self.blocks.predictor_allowed, -torch.inf)
        final_log_probs = F.log_softmax(torch.logsumexp(log_probs + log_weights[:, None], 0), -1)
        probability = final_log_probs[1].exp()
        if not torch.isfinite(final_log_probs).all():
            raise RuntimeError("Nonfinite final probabilities.")
        row = None
        if record:
            p = float(probability.detach())
            values = {key: float(log_probs[i, 1].exp().detach()) for i, key in enumerate(self.ids)
                      if self.blocks.predictor_allowed[i]}
            pred_weights = {key: float(prediction_weights[i].detach()) for i, key in enumerate(self.ids)
                            if self.blocks.predictor_allowed[i]}
            traces += [{"kind": "data_mask", "agent_id": key,
                        "eligible_chunks": sum(eligible[i]), "mask": self._stats(weights[i])}
                       for i, key in enumerate(self.ids)]
            traces.append({"kind": "latent_prediction", "probability": p, "predictor_weights": pred_weights})
            row = prediction_row(self.args, patient, p, values, pred_weights, traces,
                protocol="native_full_state_masks_v1", updates=n * (self.config["max_depth"] + 1))
        return final_log_probs, row

    def forward_batch(self, patients, record=True):
        started = time.perf_counter()
        outputs = [self._patient(patient, record) for patient in patients]
        probabilities = torch.stack([o[0] for o in outputs])
        zero = probabilities.new_zeros(())
        return {"log_probabilities": probabilities, "probabilities": probabilities[:, 1].exp(),
                "results": [o[1] for o in outputs] if record else [], "regularization": zero,
                "regularizers": {key: zero for key in ("data", "overlap", "balance", "communication")},
                "seconds": time.perf_counter() - started}


def prediction_row(args, patient, probability, values, weights, traces, protocol, updates):
    label = LABEL_KEYS[args.task]
    risk = PROBABILITY_KEYS[args.task]
    return {"stay_id": str(patient["stay_id"]), "subject_id": patient.get("subject_id"),
        **({"sample_id": patient["sample_id"], "prediction_hour": patient["prediction_hour"]} if "sample_id" in patient else {}),
        "task": args.task, "prediction_available": True, "prediction_failure": None,
        "predictions": {label: int(probability >= .5), risk: probability},
        "agent_probabilities": values, "predictor_ids": list(values), "predictor_weights": weights,
        "aggregation": "weighted_mean", "execution_mode": "latent", "protocol": protocol,
        "omitted_agents": [], "total_tool_actions": 0, "latent_agent_updates": updates,
        "stop_reason": "communication_depth_limit", "pending_queries": [], "traces": traces,
        "available_modalities": patient["available_modalities"], "complete_case": patient["complete_case"],
        "ehr_truncated": patient.get("ehr_truncated", False)}


PAPER_SOURCE = "https://github.com/Gen-Verse/LatentMAS"
PAPER_DEFAULTS = {"topology": "sequential", "latent_steps": 40,
                  "solver_max_tokens": 512, "temperature": .7, "top_p": .95,
                  "memory_flow": "official_hf_accumulated_kv"}


def validate_paper_card(card, args):
    """Clinical adaptation of the authors' HF alignment and KV-transfer method."""
    card = deepcopy(card)
    _fields(card, {"schema_version", "name", "description", "execution_mode",
        "aggregation", "agents", "edges", "paper", "provenance"}, "paper card")
    if args.mode != "inference" or args.training_method != "none":
        raise ValueError("Paper LatentMAS uses inference with training_method=none.")
    if card.get("schema_version") != 3 or not card.get("name"):
        raise ValueError("Paper cards require schema_version=3 and a name.")
    config = card.setdefault("paper", {})
    _fields(config, PAPER_DEFAULTS, "paper configuration")
    config = {**PAPER_DEFAULTS, **config}
    if config["topology"] not in {"sequential", "hierarchical"}:
        raise ValueError("Paper topology must be sequential or hierarchical.")
    if config["memory_flow"] != "official_hf_accumulated_kv":
        raise ValueError("This baseline follows the official Hugging Face loop's accumulated KV cache.")
    for field in ("latent_steps", "solver_max_tokens"):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"paper.{field} must be a positive integer.")
    if not 0 < config["top_p"] <= 1 or not 0 < config["temperature"] < float("inf"):
        raise ValueError("Invalid paper sampling settings.")
    expected = (["planner", "critic", "refiner", "solver"] if config["topology"] == "sequential"
                else ["math", "science", "code", "summarizer"])
    if [a.get("id") for a in card.get("agents", [])] != expected:
        raise ValueError(f"Paper card agents must be ordered as {expected}.")
    for agent in card["agents"]:
        _fields(agent, {"id", "tools", "data_access"}, "paper agent")
        if agent.get("data_access") != {m: "all" for m in args.modalities}:
            raise ValueError("Every paper agent receives the same available patient evidence.")
    card["aggregation"] = "weighted_mean"
    card["paper"] = config
    return card


class PaperLatentArchitecture:
    """Reimplementation of the upstream Hugging Face LatentMAS procedure.

    Both prompt families retain the complete accumulated cache, exactly as the
    public run_batch loop does. Hierarchical names identify its expert prompt
    family, not independent KV branches. Clinical prompts, native VLM evidence,
    and a Yes/No risk readout adapt its multiple-choice benchmark interface.
    The solver still generates text CoT before the binary readout.
    """
    def __init__(self, args, model, processor, system_card):
        from backbones import VectorBackbone
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_paper_card(system_card, args)
        self.config = self.system_card["paper"]
        self.bridge = VectorBackbone(model, processor)
        self.bridge.paper_alignment()
        self.ids = [a["id"] for a in self.system_card["agents"]]

    def eval(self):
        self.model.eval()
        return self

    def _prompt(self, role, patient, chunks):
        # Keep paper roles. Mortality/LOS and images need a clinical question
        # instead of the upstream A/B/C/D benchmark prompt and boxed answer.
        sequential = {
            "planner": "Develop a concise plan to assess the clinical risk. Do not give the final answer.",
            "critic": "Examine the prior plan in the latent KV memory. Identify its weaknesses and useful improvements.",
            "refiner": "Use the prior plan and critique in the latent KV memory to refine the clinical assessment plan.",
            "solver": "Use the evidence and prior latent plans to reason through the clinical risk, then give your conclusion."}
        if self.config["topology"] == "sequential":
            instruction = sequential[role]
        elif role == "summarizer":
            instruction = "Combine the prior agents' latent assessments and the patient evidence. Reason through the clinical risk, then give your conclusion."
        else:
            instruction = f"Assess the clinical question from your perspective as a {role} agent. Reason through the evidence."
        prefix = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            "<|im_end|>\n<|im_start|>user\n" + instruction +
            f"\nClinical question: {TASKS[self.args.task]}\nPatient evidence:\n")
        if patient.get("source_kind") == "critical_mm":
            prefix += f"Prediction hour: {patient['prediction_hour']}. Allowed window: {patient['input_window']}.\n"
        parts = [(self.bridge.embed(prefix), None)]
        parts += [(chunk["vectors"], chunk["positions"]) for chunk in chunks]
        parts += [(self.bridge.embed("\n<|im_end|>\n<|im_start|>assistant\n"), None)]
        return parts

    def _sample(self, state, generated):
        # Same model head, temperature and nucleus sampling used by upstream.
        head = self.bridge.head
        logits = F.linear(state.to(head.weight), head.weight, head.bias).float()
        generation = self.model.generation_config
        penalty = getattr(generation, "repetition_penalty", 1.) or 1.
        if penalty != 1. and generated:
            ids = torch.tensor(sorted(set(generated)), device=logits.device)
            values = logits.index_select(0, ids)
            logits[ids] = torch.where(values < 0, values * penalty, values / penalty)
        logits = logits / self.config["temperature"]
        top_k = getattr(generation, "top_k", 50) or 0
        if top_k:
            logits = logits.masked_fill(logits < logits.topk(min(top_k, len(logits))).values[-1], -torch.inf)
        sorted_logits, indices = logits.sort(descending=True)
        removed = sorted_logits.softmax(-1).cumsum(-1) > self.config["top_p"]
        removed[1:] = removed[:-1].clone()
        removed[0] = False
        sorted_logits = sorted_logits.masked_fill(removed, -torch.inf)
        choice = torch.multinomial(sorted_logits.softmax(-1), 1)
        return int(indices[choice].item())

    @torch.no_grad()
    def _patient(self, original):
        patient = {k: v for k, v in original.items() if k not in {"labels", "label", "ground_truth"}}
        bridge = self.bridge
        chunks = bridge.native_chunks(patient)
        past, next_position, traces = None, 0, []
        for role in self.ids[:-1]:
            before = 0 if past is None else past.get_seq_length()
            print(f"Stay {patient['stay_id']}: LatentMAS {role}, {self.config['latent_steps']} latent steps", flush=True)
            state, past, next_position = bridge.paper_pass(self._prompt(role, patient, chunks), past, next_position)
            for step in range(self.config["latent_steps"]):
                aligned = bridge.align_paper_state(state)
                state, past, next_position = bridge.paper_pass([(aligned[None], None)], past, next_position)
            traces.append({"kind": "paper_latent_agent", "agent_id": role,
                "latent_steps": self.config["latent_steps"], "kv_tokens_before": before,
                "kv_tokens_after": past.get_seq_length(), "alignment": "ridge_1e-5_then_native_norm"})
        role = self.ids[-1]
        state, past, next_position = bridge.paper_pass(self._prompt(role, patient, chunks), past, next_position)
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        generated = []
        stop = "max_new_tokens"
        for step in range(self.config["solver_max_tokens"]):
            token = self._sample(state, generated)
            generated.append(token)
            vectors = bridge.embedding(torch.tensor([token], device=bridge.device)).detach()
            state, past, next_position = bridge.paper_pass([(vectors, None)], past, next_position)
            if token in eos:
                stop = "eos"
                break
        # Keep the generated reasoning in KV, then score the same binary endpoint
        # used by the clinical repository. This readout is a declared adaptation.
        tail = (("\n" if stop == "eos" else "<|im_end|>\n") + "<|im_start|>user\n" + TASKS[self.args.task] +
                " Answer Yes/No.<|im_end|>\n<|im_start|>assistant\n")
        state, past, next_position = bridge.paper_pass([(bridge.embed(tail), None)], past, next_position)
        probability = float(bridge.binary_log_probs(state)[1].exp())
        if not math.isfinite(probability):
            raise RuntimeError("Nonfinite LatentMAS risk prediction.")
        traces.append({"kind": "paper_final_solver", "agent_id": role,
            "text": self.processor.tokenizer.decode(generated, skip_special_tokens=True),
            "tokens": len(generated), "stop": stop, "kv_tokens_after": past.get_seq_length()})
        row = prediction_row(self.args, patient, probability, {role: probability}, {role: 1.}, traces,
            protocol="latentmas_official_hf_clinical_v1", updates=len(self.ids))
        row.update(execution_mode="latent_mas_paper", stop_reason="paper_solver_complete",
                   paper_topology=self.config["topology"], paper_memory_flow=self.config["memory_flow"],
                   paper_source=PAPER_SOURCE)
        return row

    @torch.no_grad()
    def predict_batch(self, batch):
        # Each patient has a fresh cache. Variable lengths never share KV memory.
        return [self._patient(patient) for patient in batch]


def check_native_checkpoint(saved, args):
    if args.dataset != "critical_mm":
        return
    identity = saved.get("identity", {})
    expected = {"dataset": "critical_mm", "cohort": args.cohort, "task": args.task,
                "cv_rep": args.cv_rep, "fold": args.fold, "history_hours": args.hourly_history_hours}
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint task/cohort/fold/history does not match this native experiment.")
    observed = getattr(args, "native_source_provenance", None)
    if observed and identity.get("cohorts", {}).get("train", {}).get("files") != observed["files"]:
        raise ValueError("The native source files differ from the checkpoint's training source revision.")
