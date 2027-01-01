"""Proposal training, baseline training phases and validation selection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
from uuid import uuid4
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from data.data_utils import LABEL_KEYS, diagnosis_mapping_sha256
import itertools
from data.data_utils import PROBABILITY_KEYS
from tools import (ANSWER, PLAN, TEACHER, NativeEngine, messages, sample_key, signature,
                   checkpoint_info, artifact)
import sqlite3
from urllib.parse import quote


LOWER = 0.00015

UPPER = 0.0006

COUNT = 5

def sample_rates(distribution: str, sampling_seed: int) -> list[float]:
    """Use an independent sampling RNG, never a training seed or variant name."""
    rng = random.Random(sampling_seed)
    if distribution == "uniform":
        return [rng.uniform(LOWER, UPPER) for _ in range(COUNT)]
    if distribution == "log_uniform":
        return [math.exp(rng.uniform(math.log(LOWER), math.log(UPPER))) for _ in range(COUNT)]
    raise ValueError(f"Unknown sampling distribution: {distribution}")

def load_rates(path: str | Path) -> list[float]:
    """Validate a frozen set before consuming it in any variant's sweep."""
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1 or payload.get("lower") != LOWER or payload.get("upper") != UPPER:
        raise ValueError("Shared LR manifest has unexpected bounds or schema")
    rates = payload["learning_rates"]
    expected = sample_rates(payload["distribution"], payload["sampling_seed"])
    if rates != expected or len(rates) != COUNT or not all(LOWER <= lr <= UPPER for lr in rates):
        raise ValueError("Shared LR manifest is inconsistent with its recorded sampling settings")
    canonical = json.dumps(rates, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != payload["learning_rates_sha256"]:
        raise ValueError("Shared LR manifest checksum is inconsistent")
    return rates

def freeze(path: Path, distribution: str, sampling_seed: int) -> dict:
    """Create once; never redraw or overwrite an existing set."""
    rates = sample_rates(distribution, sampling_seed)
    payload = {
        "schema_version": 1, "distribution": distribution, "sampling_seed": sampling_seed,
        "lower": LOWER, "upper": UPPER, "learning_rates": rates,
        "learning_rates_sha256": hashlib.sha256(json.dumps(rates, separators=(",", ":")).encode()).hexdigest(),
        "training_seeds": [42, 77, 273],
        "scope": "Exactly this LR list must be reused for all proposal variants and ablations",
    }
    with path.open("x") as handle:
        handle.write(json.dumps(payload, indent=2) + "\n")
    load_rates(path)
    return payload

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def checkpoint_path(value):
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        path = path / "best.pt"
    if path.suffix == ".json":
        pointer = json.loads(path.read_text())
        target = pointer.get("checkpoint")
        if not target:
            raise ValueError(f"Selection file has no checkpoint: {path}")
        candidate = Path(target).expanduser()
        path = candidate if candidate.is_absolute() else path.parent / candidate
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def load_training_metadata(args):
    value = getattr(args, "latent_checkpoint", None) or getattr(args, "resume_from_checkpoint", None)
    if value:
        if getattr(args, "resolved_system_card", {}).get("execution_mode") == "latent_baseline":
            from tools import checkpoint_info
            return checkpoint_info(value)["metadata"]
        if getattr(args, "resolved_system_card", {}).get("execution_mode") == "communication_vectors":
            return read_vector_checkpoint(value)["metadata"]
        raise ValueError("Use a current proposal or baseline checkpoint.")
    raise ValueError("This source snapshot has no agent SFT trainer. Supply a latent checkpoint for latent provenance.")


def _attach_labels(rows, batch):
    for row, patient in zip(rows, batch):
        row["ground_truth"] = dict(patient["labels"])
    return rows


def _targets(args, batch, device):
    key = LABEL_KEYS[args.task]
    return torch.tensor([p["labels"][key] for p in batch], device=device, dtype=torch.long)


def _epoch_metrics(rows, task, bins):
    # Reuse precisely the test metric definitions, without bootstrap resampling.
    from evaluation import _extract_results, _point_metrics
    _, labels, predictors, aggregate, complete = _extract_results(rows, task)
    result = {}
    for name, mask in (("full", np.ones(len(labels), dtype=bool)), ("complete_case", complete)):
        result[f"{name}/n"] = int(mask.sum())
        for metric, value in _point_metrics(labels[mask], aggregate[mask], bins, aggregate=True).items():
            result[f"{name}/aggregate/{metric}"] = value
        for agent, values in predictors.items():
            for metric, value in _point_metrics(labels[mask], values[mask], bins).items():
                result[f"{name}/predictors/{agent}/{metric}"] = value
    return result


def read_vector_checkpoint(value):
    """Load only the new query protocol, keeping legacy checkpoints separate."""
    path = checkpoint_path(value)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {"blocks", "card", "card_signature", "backbone", "task", "identity",
                "trial_identity", "metadata", "initial_token_ids", "optimizer", "scheduler", "rng"}
    if saved.get("protocol") != "recipient_query_vectors_v1" or not required.issubset(saved):
        raise ValueError(f"Not a complete recipient query vector checkpoint: {path}")
    from tools import vector_signature
    if saved["card_signature"] != vector_signature(saved["card"]):
        raise ValueError("Vector checkpoint card signature is inconsistent.")
    for name in ("card_signature", "backbone", "task"):
        if saved[name] != saved["identity"].get(name):
            raise ValueError(f"Vector checkpoint identity is inconsistent for {name}.")
    if set(saved["blocks"]) != {"queries"}:
        raise ValueError("This vector protocol permits only learned communication queries.")
    return saved


def _vector_setup(args, architecture, train_loader, val_loader):
    """Validate the fixed experiment contract and the shared learning rate."""
    if getattr(args, "resume_from_checkpoint", None):
        raise ValueError("Recipient query training does not yet support resuming. Use a fresh run; no checkpoint was silently restarted.")
    if architecture.system_card["execution_mode"] != "communication_vectors":
        raise ValueError("train_vectors requires a communication_vectors card.")
    if args.batch_size != 3 or args.inference_batch_size != 3:
        raise ValueError("Recipient query experiments require patient batch size 3 for training and validation.")
    if args.seed not in {42, 77, 273} or not 1 <= args.epochs <= 40 or args.early_stopping_patience != 3:
        raise ValueError("Use seeds 42, 77 or 273, at most 40 epochs and early stopping patience 3.")
    if args.weight_decay != 0 or args.optimizer.lower() != "adamw" or args.selection_metric != "auroc":
        raise ValueError("Recipient query training uses AdamW, zero weight decay and validation AUROC selection.")
    if args.lr_scheduler not in {"linear", "cosine", "constant"} or not 0 <= args.warmup_ratio < 1:
        raise ValueError("Use a supported schedule and warmup ratio in [0, 1).")
    if args.gradient_accumulation_steps < 1 or not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        raise ValueError("Gradient accumulation and clipping settings are invalid.")
    path = getattr(args, "learning_rate_manifest", None)
    index = getattr(args, "learning_rate_index", None)
    if not path or type(index) is not int or not 0 <= index < 5:
        raise ValueError("Provide the shared --learning_rate_manifest and a zero based --learning_rate_index in 0..4.")
    rates = load_rates(path)
    canonical_rates = load_rates(Path(__file__).resolve().parent / "System_Cards/shared_learning_rates.json")
    if rates != canonical_rates:
        raise ValueError("Every proposal and ablation must use the single delivered five-rate set.")
    if args.learning_rate != rates[index]:
        raise ValueError("The trial learning rate differs from its entry in the shared manifest.")
    named = dict(architecture.blocks.named_parameters())
    if set(named) != {"queries"} or not named["queries"].requires_grad or not named["queries"].numel():
        raise ValueError("Only the nonempty communication query tensor may be trainable.")
    if any(p.requires_grad or p.grad is not None for p in architecture.model.parameters()):
        raise ValueError("Every backbone weight must be frozen and have no parameter gradient.")
    for loader in (train_loader, val_loader):
        if loader.batch_size != 3 or loader.drop_last or not len(loader.dataset):
            raise ValueError("Loaders must retain all selected examples, including the final partial batch, with batch size 3.")
        if len(loader) != math.ceil(len(loader.dataset) / 3):
            raise ValueError("Loader length differs from the complete selected cohort.")
    labels = getattr(val_loader.dataset, "label_classes", None)
    if labels is None:
        labels = {record["labels"][LABEL_KEYS[args.task]] for record in val_loader.dataset.records}
    if labels != {0, 1}:
        raise ValueError("Validation AUROC requires both outcome classes.")
    return {"path": str(Path(path).expanduser().resolve()),
            "sha256": hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest(),
            "learning_rates": rates, "selected_index": index}


def _vector_identity(args, architecture, train_loader, val_loader, manifest):
    """Keep cohort and optimizer identity constant across the five LR trials."""
    from tools import vector_signature
    if args.dataset == "critical_mm":
        cohorts = {"train": train_loader.dataset.provenance, "val": val_loader.dataset.provenance}
    else:
        root = Path(args.output_dir) / "cohorts"
        cohorts = {split: json.loads((root / f"{split}.json").read_text()) for split in ("train", "val")}
    setup = {key: getattr(args, key) for key in (
        "epochs", "batch_size", "inference_batch_size", "gradient_accumulation_steps",
        "optimizer", "weight_decay", "lr_scheduler", "warmup_ratio", "max_grad_norm",
        "early_stopping_patience", "early_stopping_min_delta", "gradient_checkpointing")}
    return {"protocol": "recipient_query_vectors_v1", "card_signature": vector_signature(architecture.system_card),
            "backbone": architecture.bridge.provenance(), "task": args.task, "dataset": args.dataset,
            "cohort": getattr(args, "cohort", None), "seed": args.seed, "cohorts": cohorts,
            "optimizer_setup": setup, "shared_learning_rates_sha256": manifest["sha256"],
            "loss": "mean_agent_full_vocabulary_ce"}


def _vector_rows(output, batch, predictors, task, seen):
    """Reject missing, reordered, duplicate or failed predictions before metrics."""
    from data.data_utils import PROBABILITY_KEYS
    rows = output["results"]
    logits, probabilities = output["full_logits"], output["probabilities"]
    if len(rows) != len(batch) or tuple(logits.shape[:2]) != (len(batch), len(predictors)) or logits.ndim != 3:
        raise RuntimeError("The vector model did not return one full vocabulary prediction per patient and agent.")
    if tuple(probabilities.shape) != (len(batch),) or not torch.isfinite(probabilities).all():
        raise RuntimeError("The vector model returned invalid aggregate probabilities.")
    values = probabilities.detach().cpu().tolist()
    for row, patient, probability in zip(rows, batch, values):
        expected = str(patient.get("sample_id", patient["stay_id"]))
        actual = str(row.get("sample_id", row.get("stay_id")))
        if actual != expected or expected in seen or str(row.get("stay_id")) != str(patient["stay_id"]):
            raise RuntimeError("A vector example is missing, duplicated or associated with the wrong patient.")
        if row.get("prediction_available") is False or set(row.get("agent_probabilities", {})) != set(predictors):
            raise RuntimeError(f"A patient or agent prediction failed for {expected}.")
        stored = row.get("predictions", {}).get(PROBABILITY_KEYS[task])
        if stored is None or not math.isfinite(float(stored)) or not math.isclose(float(stored), probability, rel_tol=1e-6, abs_tol=1e-7):
            raise RuntimeError(f"Returned and recorded vector probabilities differ for {expected}.")
        if row.get("aggregation") != "mean":
            raise RuntimeError("Recipient query predictions require an equal mean of all agents.")
        if patient["labels"][LABEL_KEYS[task]] not in (0, 1):
            raise ValueError("A vector training target is not binary.")
        seen.add(expected)
    return _attach_labels(rows, batch)


def train_vectors(args, architecture, train_loader, val_loader, wandb_run):
    """Train only communication queries with mean full vocabulary agent CE."""
    import time
    from evaluation import PredictionBuffer
    manifest = _vector_setup(args, architecture, train_loader, val_loader)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("best.pt", "last.pt", "training_summary.json", "training_failure.json", "history.jsonl", "training", "validation")):
        raise FileExistsError("Vector training needs a fresh run directory; existing checkpoints and JSONL files were preserved.")
    identity = _vector_identity(args, architecture, train_loader, val_loader, manifest)
    trial_identity = {**identity, "learning_rate": args.learning_rate, "learning_rate_index": manifest["selected_index"]}
    parameters = list(architecture.blocks.parameters())
    predictors = [agent["id"] for agent in architecture.system_card["agents"]]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.)
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    planned_updates = updates_per_epoch * args.epochs
    warmup = int(planned_updates * args.warmup_ratio)

    def rate(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        fraction = min(1., max(0., (step - warmup) / max(1, planned_updates - warmup)))
        return 1. if args.lr_scheduler == "constant" else .5 * (1 + math.cos(math.pi * fraction)) if args.lr_scheduler == "cosine" else 1 - fraction

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    metadata = {**identity["optimizer_setup"], "training_method": "communication_vectors",
        "train_target": "communication_queries", "agent_weights_frozen": True,
        "loss_reduction": "mean_patient_mean_agent_full_vocabulary_ce", "seed": args.seed,
        "learning_rate": args.learning_rate, "learning_rate_manifest": manifest,
        "num_train_samples": len(train_loader.dataset), "num_val_samples": len(val_loader.dataset),
        "trainable_parameters": sum(p.numel() for p in parameters), "selection_metric": "full/aggregate/auroc",
        "communication_hops": architecture.system_card["vectors"]["hops"], "resume_supported": False,
        "adapter_method": None, "lora_rank": None, "lora_alpha": None,
        "sample_unit": "prediction_example" if args.dataset == "critical_mm" else "patient_stay",
        "train_metric_protocol": "Online predictions collected during optimizer updates"}
    save_json(root / "training_metadata.json", metadata)
    save_json(root / "training_identity.json", identity)
    best_auc, patience_auc, best_epoch, stale, updates, last_epoch = -math.inf, -math.inf, 0, 0, 0, 0
    phase, epoch, batch_number, current_ids = "setup", 0, 0, []
    totals = {"training_active_seconds": 0., "validation_active_seconds": 0.,
              "training_forward_seconds": 0., "validation_forward_seconds": 0.,
              "training_examples": 0, "validation_examples": 0,
              "training_usage": {}, "validation_usage": {}}
    cuda_devices = {p.device for p in list(architecture.model.parameters()) + parameters if p.is_cuda}

    def synchronize():
        for device in cuda_devices:
            torch.cuda.synchronize(device)

    def run_phase(loader, training):
        nonlocal updates, phase, batch_number, current_ids
        phase = "training" if training else "validation"
        architecture.train(training)
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch, 0)
        directory = root / phase / f"epoch_{epoch:02d}"
        directory.mkdir(parents=True, exist_ok=False)
        if hasattr(architecture, "set_trace_phase"):
            architecture.set_trace_phase(f"{phase}/epoch_{epoch:02d}")
        buffer = PredictionBuffer(len(loader.dataset), args.task, predictors, aggregation="mean")
        seen, loss_sum, group_examples = set(), 0., 0
        optimizer.zero_grad(set_to_none=True)
        with (torch.enable_grad() if training else torch.no_grad()), (directory / "predictions.jsonl").open("x") as handle:
            for batch_number, batch in enumerate(tqdm(loader, desc=f"{phase.capitalize()} epoch {epoch}", unit="batch"), 1):
                expected = min(3, len(loader.dataset) - (batch_number - 1) * 3)
                if len(batch) != expected or not batch:
                    raise RuntimeError("Loader changed patient batch size or omitted selected examples.")
                current_ids = [str(p.get("sample_id", p["stay_id"])) for p in batch]
                synchronize()
                started = time.perf_counter()
                output = architecture.forward_batch(batch, record=True)
                loss = architecture.answer_loss(output, _targets(args, batch, output["full_logits"].device))
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise RuntimeError("Full vocabulary vector cross entropy is nonfinite or not scalar.")
                if training:
                    (loss * len(batch)).backward()
                    group_examples += len(batch)
                    if batch_number % args.gradient_accumulation_steps == 0 or batch_number == len(loader):
                        for parameter in parameters:
                            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                                raise RuntimeError("Communication queries have a missing or nonfinite gradient.")
                            parameter.grad.div_(group_examples)
                        norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
                        if updates == 0:
                            gradient = float(architecture.blocks.queries.grad.norm())
                            if not math.isfinite(gradient) or gradient <= 0:
                                raise RuntimeError("No gradient reached the communication queries through the frozen backbone.")
                            save_json(root / "first_batch_gradients.json", {"queries": gradient, "backbone_weights_frozen": True})
                        if any(p.grad is not None for p in architecture.model.parameters()):
                            raise RuntimeError("Frozen backbone weights accumulated parameter gradients.")
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        group_examples = 0
                        updates += 1
                        if wandb_run is not None:
                            wandb_run.log({"optimizer/updates": updates, "optimizer/lr": scheduler.get_last_lr()[0], "optimizer/gradient_norm": float(norm), "epoch": epoch})
                synchronize()
                totals[f"{phase}_active_seconds"] += time.perf_counter() - started
                seconds = float(output["seconds"])
                if not math.isfinite(seconds) or seconds < 0:
                    raise RuntimeError("Vector forward execution time is invalid.")
                totals[f"{phase}_forward_seconds"] += seconds
                usage = output.get("usage", {})
                if not {"generated_text_tokens", "latent_positions"}.issubset(usage):
                    raise RuntimeError("Vector output must report generated text tokens and latent positions.")
                for key, value in usage.items():
                    if type(value) is not int or value < 0:
                        raise RuntimeError(f"Invalid vector usage count: {key}")
                    totals[f"{phase}_usage"][key] = totals[f"{phase}_usage"].get(key, 0) + value
                rows = _vector_rows(output, batch, predictors, args.task, seen)
                buffer.extend(rows)
                for row in rows:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
                loss_sum += float(loss.detach()) * len(batch)
                totals[f"{phase}_examples"] += len(batch)
                current_ids = []
                del output, loss
        if len(buffer) != len(loader.dataset) or group_examples:
            raise RuntimeError("Epoch did not process every selected example and gradient accumulation group.")
        return buffer, loss_sum / len(buffer)

    try:
        for epoch in range(1, args.epochs + 1):
            train_buffer, train_loss = run_phase(train_loader, True)
            val_buffer, val_loss = run_phase(val_loader, False)
            _, labels, _, probabilities, _ = val_buffer.arrays()
            auc = float(roc_auc_score(labels, probabilities))
            if not math.isfinite(auc):
                raise RuntimeError("Validation AUROC is nonfinite.")
            train_metrics = _epoch_metrics(train_buffer, args.task, args.ece_bins)
            val_metrics = _epoch_metrics(val_buffer, args.task, args.ece_bins)
            improved = auc > best_auc
            if improved:
                best_auc, best_epoch = auc, epoch
            if auc > patience_auc + args.early_stopping_min_delta:
                patience_auc, stale = auc, 0
            else:
                stale += 1
            record = {"epoch": epoch, "optimizer_updates": updates, "train_cross_entropy": train_loss,
                "validation_cross_entropy": val_loss, "validation_auroc": auc,
                "best_validation_auroc": best_auc, "best_epoch": best_epoch, "epochs_without_improvement": stale,
                "train_examples": len(train_buffer), "validation_examples": len(val_buffer),
                "train_metrics": train_metrics, "validation_metrics": val_metrics, "cumulative_execution": totals}
            with (root / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
            numpy_state = np.random.get_state()
            checkpoint = {"protocol": "recipient_query_vectors_v1", "blocks": architecture.blocks.state_dict(),
                "card": architecture.system_card, "card_signature": identity["card_signature"],
                "backbone": identity["backbone"], "task": args.task, "identity": identity, "trial_identity": trial_identity,
                "initial_token_ids": list(architecture.blocks.initial_token_ids),
                "metadata": {**metadata, "checkpoint_epoch": epoch, "best_epoch": best_epoch},
                "epoch": epoch, "best_auc": best_auc, "best_epoch": best_epoch, "stale_epochs": stale,
                "patience_best_auc": patience_auc, "optimizer_updates": updates, "execution": totals,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "loader": train_loader.generator.get_state() if train_loader.generator is not None else None,
                    "numpy": {"algorithm": numpy_state[0], "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
                              "position": int(numpy_state[2]), "has_gaussian": int(numpy_state[3]), "cached_gaussian": float(numpy_state[4])}}}
            for name in (["best.pt", "last.pt"] if improved else ["last.pt"]):
                temporary = root / f".{name}.{uuid4().hex}.tmp"
                torch.save(checkpoint, temporary)
                os.replace(temporary, root / name)
            save_json(root / "best_checkpoint.json", {"checkpoint": str((root / "best.pt").resolve()),
                "epoch": best_epoch, "validation_auroc": best_auc, "learning_rate": args.learning_rate})
            last_epoch = epoch
            if wandb_run is not None:
                wandb_run.log({"epoch": epoch, "train/cross_entropy": train_loss, "val/cross_entropy": val_loss,
                    **{f"train/{key}": value for key, value in train_metrics.items() if value is not None},
                    **{f"val/{key}": value for key, value in val_metrics.items() if value is not None},
                    "val/best_auroc": best_auc, "val/stale_epochs": stale})
            print(json.dumps({key: value for key, value in record.items() if key not in {"train_metrics", "validation_metrics", "cumulative_execution"}}), flush=True)
            if stale >= 3:
                break
        summary = {"status": "completed", "last_epoch": last_epoch, "best_epoch": best_epoch,
            "best_validation_auroc": best_auc, "learning_rate": args.learning_rate,
            "checkpoint": str((root / "best.pt").resolve()), "identity": identity,
            "trial_identity": trial_identity, "training_metadata": metadata, "execution": totals,
            "trainable_parameters": metadata["trainable_parameters"], "optimizer_updates": updates}
        save_json(root / "training_summary.json", summary)
        if wandb_run is not None:
            wandb_run.summary.update({"best_validation_auroc": best_auc, "best_epoch": best_epoch,
                "best_checkpoint": summary["checkpoint"], "optimizer_updates": updates, "execution": totals})
        return summary
    except Exception as error:
        save_json(root / "training_failure.json", {"phase": phase, "epoch": epoch, "batch": batch_number,
            "current_batch_sample_ids": current_ids, "last_completed_epoch": last_epoch,
            "error_type": type(error).__name__, "error": str(error), "execution": totals})
        raise


def latcom_stage1_weights(update, total_updates):
    """Approved explicit linear schedules; these are not a reported paper rule."""
    if type(update) is not int or type(total_updates) is not int or total_updates < 1 or not 0 <= update < total_updates:
        raise ValueError("Use a zero based optimizer update within the planned Stage 1 update count.")
    fraction = update / max(1, total_updates - 1)
    return {"contrast": 0.01 + (0.5 - 0.01) * fraction,
            "alignment": 0.01 + (0.2 - 0.01) * fraction}


def _normalize_identity(value):
    """Strip legacy non-deterministic ParquetSchema object-repr hashes while keeping all file/cohort hashes."""
    if not isinstance(value, dict):
        return value
    cleaned = json.loads(json.dumps(value))
    def _clean_files(node):
        if isinstance(node, dict):
            files = node.get("files")
            if isinstance(files, dict):
                for entry in files.values():
                    if isinstance(entry, dict):
                        entry.pop("schema_sha256", None)
            for child in node.values():
                _clean_files(child)
    _clean_files(cleaned)
    return cleaned


def select_best(runs_root, output, expected_trials=5):
    """Only completed training summaries and validation scores are consulted."""
    summaries = sorted(Path(runs_root).resolve().rglob("training_summary.json"))
    candidates, identities = [], []
    for path in summaries:
        value = json.loads(path.read_text())
        if value.get("status") != "completed":
            continue
        score = value["best_validation_auroc"]
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"Invalid validation score: {path}")
        identity = _normalize_identity(value["identity"])
        identities.append(identity)
        checkpoint = checkpoint_path(value["checkpoint"])
        candidates.append({"checkpoint": str(checkpoint), "validation_auroc": score,
            "learning_rate": value["learning_rate"],
            "learning_rate_index": value.get("trial_identity", {}).get("learning_rate_index"),
            "best_epoch": value["best_epoch"],
            "system_card": str(path.parent / "system_card.json"), "run": str(path.parent)})
    if len(candidates) != expected_trials:
        raise ValueError(f"Expected {expected_trials} completed trials, found {len(candidates)}. Selection was not written.")
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("Trials differ in backbone, card structure, task, seed, or train/validation cohorts.")
    if len({item["learning_rate"] for item in candidates}) != expected_trials:
        raise ValueError("Expected one completed trial per distinct learning rate.")
    candidates.sort(key=lambda item: (-item["validation_auroc"], item["learning_rate"]))
    selection = {**candidates[0], "selection_metric": "full validation AUROC",
        "candidates": candidates, "test_used_for_selection": False}
    save_json(output, selection)
    print(json.dumps(selection, indent=2), flush=True)
    return selection


# Baseline training targets and optimizer

def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            value.update(part)
    return value.hexdigest()


def training_identity(args, loader):
    if args.dataset == "critical_mm":
        source = dict(loader.dataset.provenance)
        source.pop("seed", None)
    else:
        source = json.loads((Path(args.output_dir) / "cohorts/train.json").read_text())
        source.pop("seed", None)
    teacher_max = getattr(args, "teacher_max_new_tokens", None) or args.max_new_tokens
    return {"source": source, "model_id": args.model_id, "model_revision": args.model_revision,
            "task": args.task, "modalities": args.modalities, "teacher_seed": 42,
            "teacher_max_tokens": teacher_max, "teacher_known_outcomes": "training only",
            "diagnosis_names_sha256": diagnosis_mapping_sha256(args.diagnosis_names_csv) if args.diagnosis_names_csv else None}


def _batched_prepare_generate(engine, conversations, max_new_tokens, batch_size):
    """Batched greedy generation for teacher targets (no continuous slots injected)."""
    tokenizer = engine.tokenizer
    eos = engine.model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    pad_id = tokenizer.pad_token_id
    special = set(tokenizer.all_special_ids)

    def sort_key(idx):
        conv = conversations[idx]
        text_len = 0
        has_img = 0
        for msg in conv:
            content = msg.get("content", [])
            if isinstance(content, str):
                text_len += len(content)
            else:
                for part in content:
                    if part.get("type") == "image":
                        has_img = 1
                    elif part.get("type") == "text":
                        text_len += len(part.get("text", ""))
        return (has_img, text_len)

    order = sorted(range(len(conversations)), key=sort_key)
    results = [None] * len(conversations)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            chunk_idx = order[start:start + batch_size]
            chunk_convs = [conversations[i] for i in chunk_idx]
            inputs, images = engine.bridge.prepare(chunk_convs, check_length=False)
            prompt_len = inputs["input_ids"].shape[1]
            engine.bridge.check_length(prompt_len + max_new_tokens)
            outputs = engine.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            engine.usage["input_positions"] += int(inputs["attention_mask"].sum())
            engine.usage["input_images"] += sum(images)
            for row, orig_i in enumerate(chunk_idx):
                raw_ids = outputs[row, prompt_len:].tolist()
                clean_ids = []
                for tid in raw_ids:
                    tid = int(tid)
                    if tid in eos_ids or (pad_id is not None and tid == pad_id):
                        break
                    clean_ids.append(tid)
                engine.usage["generated_positions"] += len(clean_ids)
                engine.usage["generated_text_tokens"] += sum(int(t not in special) for t in clean_ids)
                text = tokenizer.decode(clean_ids, skip_special_tokens=True)
                results[orig_i] = {"ids": clean_ids, "text": text}
    return results


def prepare_targets(args, model, processor, train_loader):
    """Generate source plans and supervised rationales without visiting validation/test."""
    root = Path(args.output_dir)
    if not len(train_loader.dataset):
        raise ValueError("Target preparation requires a nonempty training cohort.")
    manifest_path = root / "target_manifest.json"
    if manifest_path.exists():
        raise FileExistsError("Existing completed targets were preserved; use their completed manifest or a fresh directory.")
    path = root / "targets.sqlite"
    engine = NativeEngine(model, processor, args)
    model.eval().requires_grad_(False)
    identity = training_identity(args, train_loader)
    teacher_max = identity["teacher_max_tokens"]
    prep_bs = max(1, int(getattr(args, "prepare_batch_size", 8)))
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS targets (sample_id TEXT PRIMARY KEY, stay_id TEXT NOT NULL, source_count INTEGER NOT NULL, payload TEXT NOT NULL)")
    existing = {row[0] for row in db.execute("SELECT sample_id FROM targets")}
    count = len(existing)
    available_count = sum(1 for row in db.execute("SELECT source_count FROM targets") if row[0] > 0)
    pending_patients = []

    def flush_chunk(chunk):
        nonlocal count, available_count
        if not chunk:
            return
        prompts, meta = [], []
        records = {}
        for patient in chunk:
            key = sample_key(patient)
            outcome = "Yes" if patient["labels"][LABEL_KEYS[args.task]] else "No"
            clean = {k: v for k, v in patient.items() if k not in {"labels", "label", "ground_truth"}}
            records[key] = {"sample_id": key, "stay_id": str(patient["stay_id"]), "plans": {}, "rationales": {},
                            "available_modalities": list(patient["available_modalities"])}
            for modality in args.modalities:
                access = {modality: "all"}
                prompts.append(messages(clean, args.task, access, agent=modality, instruction=PLAN))
                meta.append((key, "plan", modality))
                if modality in patient["available_modalities"]:
                    prompts.append(messages(clean, args.task, access, agent=modality, instruction=TEACHER, outcome=outcome))
                    meta.append((key, "rationale", modality))
            prompts.append(messages(clean, args.task, {m: "all" for m in args.modalities},
                                    instruction=TEACHER, outcome=outcome))
            meta.append((key, "rationale", "all"))

        generated = _batched_prepare_generate(engine, prompts, teacher_max, prep_bs)
        for (key, kind, modality), out in zip(meta, generated):
            if kind == "plan":
                records[key]["plans"][modality] = {"ids": out["ids"], "text": out["text"]}
            else:
                text = out["text"].strip()
                if not text:
                    raise RuntimeError("Empty rationale target for " + key + "/" + modality)
                records[key]["rationales"][modality] = text

        for patient in chunk:
            key = sample_key(patient)
            source_count = len(patient["available_modalities"])
            available_count += int(source_count > 0)
            db.execute("INSERT OR REPLACE INTO targets VALUES (?, ?, ?, ?)",
                       (key, str(patient["stay_id"]), source_count, json.dumps(records[key])))
            existing.add(key)
            count += 1
        db.commit()
        print(json.dumps({"phase": "prepare", "completed_training_examples": count}), flush=True)

    with torch.no_grad():
        for batch in train_loader:
            for patient in batch:
                key = sample_key(patient)
                if key in existing:
                    continue
                pending_patients.append(patient)
                if len(pending_patients) >= max(4, prep_bs):
                    flush_chunk(pending_patients)
                    pending_patients = []
        flush_chunk(pending_patients)

    if count < len(train_loader.dataset):
        raise RuntimeError("Teacher preparation did not cover the complete training cohort.")
    db.close()
    result = {"status": "completed", "protocol": "clinical_training_targets_v1", "identity": identity,
              "database": str(path.resolve()), "database_sha256": sha256(path), "training_examples": count,
              "stage1_eligible_examples": available_count, "stage1_no_available_source": count - available_count,
              "teacher_provenance": engine.bridge.provenance(), "usage": engine.usage,
              "validation_or_test_outcomes_used": False}
    manifest_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def _compatible_target_identity(saved, expected):
    if saved == expected or _normalize_identity(saved) == _normalize_identity(expected):
        return True
    # Allow a larger superset teacher bank (e.g. N=1000) to serve nested subsets (N=10, 50, 100, 500).
    for key in ("model_id", "model_revision", "task", "modalities", "teacher_seed",
                "teacher_max_tokens", "teacher_known_outcomes", "diagnosis_names_sha256"):
        if saved.get(key) != expected.get(key):
            return False
    s_src, e_src = saved.get("source", {}), expected.get("source", {})
    if s_src.get("smoke_validation_only") or e_src.get("smoke_validation_only"):
        return s_src == e_src
    if s_src.get("dataset") != e_src.get("dataset") or s_src.get("cohort") != e_src.get("cohort"):
        return False
    if s_src.get("source_sha256") != e_src.get("source_sha256"):
        return False
    if s_src.get("stay_level_landmark") != e_src.get("stay_level_landmark"):
        return False
    if s_src.get("stay_ids") and e_src.get("stay_ids"):
        return set(e_src["stay_ids"]).issubset(set(s_src["stay_ids"]))
    return False


class TargetBank:
    def __init__(self, path, expected_identity):
        self.manifest = json.loads(artifact(path, "target_manifest.json").read_text())
        if (self.manifest.get("status") != "completed"
                or self.manifest.get("protocol") != "clinical_training_targets_v1"
                or not _compatible_target_identity(self.manifest.get("identity"), expected_identity)):
            raise ValueError("Teacher targets do not match this training cohort and backbone.")
        database = Path(self.manifest["database"])
        if sha256(database) != self.manifest["database_sha256"]:
            raise ValueError("Teacher target database changed after preparation.")
        self.db = sqlite3.connect("file:" + quote(str(database)) + "?mode=ro", uri=True)

    def get(self, patient):
        row = self.db.execute("SELECT stay_id, payload FROM targets WHERE sample_id=?", (sample_key(patient),)).fetchone()
        if row is None or row[0] != str(patient["stay_id"]):
            raise KeyError("Missing or mismatched training teacher target: " + sample_key(patient))
        return json.loads(row[1])

    def close(self):
        self.db.close()

def adamw_chunk(weight, gradient, first, second, *, step, lr, betas, eps, decay):
    beta1, beta2 = betas
    first.mul_(beta1).add_(gradient, alpha=1-beta1)
    second.mul_(beta2).addcmul_(gradient, gradient, value=1-beta2)
    denominator = second.sqrt().div_(math.sqrt(1-beta2**step)).add_(eps)
    weight.mul_(1-lr*decay).addcdiv_(first, denominator, value=-lr/(1-beta1**step))


class FP32MasterAdamW(torch.optim.Optimizer):
    """Keep small updates in FP32 and copy weights back to native model dtype.

    Chunking bounds temporary FP32 gradient/denominator storage. Each parameter's
    original gradient is released after its update. Master weights and moments
    live on CPU under the explicit offload profile. Update equations are AdamW.
    """
    def __init__(self, params, lr, betas=(.9, .999), eps=1e-8, weight_decay=0., chunk_elements=1 << 24, state_device="cpu"):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.chunk_elements = chunk_elements
        self.state_device = state_device

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("This optimizer does not accept a closure.")
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise ValueError("FP32 master AdamW requires dense gradients.")
                state = self.state[parameter]
                if not state:
                    state["master"] = parameter.detach().to(device=self.state_device, dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
                    state["first"] = torch.zeros_like(state["master"])
                    state["second"] = torch.zeros_like(state["master"])
                    state["step"] = 0
                state["step"] += 1
                gradient = parameter.grad.detach().reshape(-1)
                master, first, second = [state[key].view(-1) for key in ("master", "first", "second")]
                dev = parameter.device
                p_flat = parameter.detach().view(-1) if parameter.is_contiguous() else None
                for start in range(0, master.numel(), self.chunk_elements):
                    end = min(start + self.chunk_elements, master.numel())
                    m = master[start:end].to(dev)
                    g = gradient[start:end].to(device=dev, dtype=torch.float32)
                    f = first[start:end].to(dev)
                    s = second[start:end].to(dev)
                    adamw_chunk(m, g, f, s, step=state["step"], lr=group["lr"], betas=group["betas"], eps=group["eps"], decay=group["weight_decay"])
                    if p_flat is not None:
                        p_flat[start:end].copy_(m)
                    master[start:end].copy_(m)
                    first[start:end].copy_(f)
                    second[start:end].copy_(s)
                if p_flat is None:
                    parameter.copy_(state["master"])
                parameter.grad = None
        return None


# Baseline training phases

def binary_target(architecture, patient):
    yes = patient["labels"][LABEL_KEYS[architecture.args.task]]
    return [architecture.engine.yes_id if yes else architecture.engine.no_id]


def token_ce(output, ids):
    target = torch.tensor(ids, device=output["logits"].device)
    return F.cross_entropy(output["logits"].float(), target)


def js_divergence(left, right):
    """Tokenwise Jensen Shannon divergence in nats over the entire vocabulary."""
    p = left.float().softmax(-1).clamp_min(1e-8)
    q = right.float().softmax(-1).clamp_min(1e-8)
    mean = .5 * (p + q)
    return .5 * ((p * (p.log() - mean.log())).sum(-1) + (q * (q.log() - mean.log())).sum(-1)).mean()


def _cached_interlat_send(architecture, patient, agent, ids, rollout_cache):
    if rollout_cache is None:
        hidden, _ = architecture.tools.interlat_send(patient, agent, ids)
        return hidden
    key = ("interlat", architecture.args.task, sample_key(patient), agent["id"], len(ids))
    cached = rollout_cache.get(key)
    if cached is None:
        hidden, _ = architecture.tools.interlat_send(patient, agent, ids)
        rollout_cache[key] = hidden.detach().cpu()
        return hidden
    return cached.to(device=architecture.engine.device, non_blocking=True)


def interlat_loss(architecture, patient, negative, bank, rollout_cache=None):
    record, wrong = bank.get(patient), bank.get(negative)
    latent, plans, mismatched = [], [], []
    for agent in architecture.agents:
        ids = record["plans"][agent["id"]]["ids"]
        hidden = _cached_interlat_send(architecture, patient, agent, ids, rollout_cache)
        other = _cached_interlat_send(architecture, negative, agent, wrong["plans"][agent["id"]]["ids"], rollout_cache)
        if len(other) < len(hidden):
            other = other.repeat((math.ceil(len(hidden) / len(other)), 1))[:len(hidden)] + torch.randn_like(hidden) * .01
        else:
            other = other[:len(hidden)]
        latent.append(hidden); mismatched.append(other); plans.extend(ids)
    target = binary_target(architecture, patient)
    with torch.no_grad():
        negative_output = architecture.tools.interlat_receive(patient, torch.cat(mismatched), plans=plans, target=target, training=True)
        plan_text = "\n".join(record["plans"][a["id"]]["text"] for a in architecture.agents)
        plan_output = architecture.engine.features(messages(patient, architecture.args.task, {},
                                                   incoming="<bop>\n" + plan_text + "\n<eop>"), target_ids=target)
    normal = architecture.tools.interlat_receive(patient, torch.cat(latent), plans=plans, target=target, training=True)
    module = architecture.blocks["interlat"]
    logits = normal["logits"][None]
    # Upstream helpers use these values only as a supervised-position mask.
    # A neutral value avoids their Qwen-specific newline/control-token IDs.
    labels = torch.zeros((1, len(target)), dtype=torch.long, device=logits.device)
    attention = torch.ones_like(labels)
    plan_loss = module.calculate_plan_similarity_loss(logits, plan_output["logits"][None], attention, attention, labels, labels)
    contrast = module.calculate_random_contrast_loss(logits, negative_output["logits"][None], attention, attention, labels, labels)
    module.adjust_weights_dynamically(contrast, plan_loss)
    return token_ce(normal, target) + module.plan_similarity_weight * plan_loss + module.random_contrast_weight * contrast


def recursive_inner_loss(architecture, patient, bank):
    record = bank.get(patient)
    losses = []
    for agent in architecture.agents:
        ids = record["plans"][agent["id"]]["ids"]
        with torch.no_grad():
            features = architecture.engine.features(messages(patient, architecture.args.task, agent["data_access"],
                                                      agent=agent["id"], instruction=PLAN), target_ids=ids, need_logits=False)
            target = architecture.engine.bridge.embed_tokens(ids).float()
        aligned = architecture.blocks["inner"][agent["id"]](features["states"].to(dtype=architecture.engine.bridge.dtype)).float()
        settings = architecture.system_card["training"]["recursive_inner"]
        losses.append(settings["cosine_weight"] * (1 - F.cosine_similarity(aligned, target, dim=-1)).mean()
                      + settings["mse_weight"] * F.mse_loss(aligned, target))
    return torch.stack(losses).mean()


def recursive_outer_loss(architecture, patient, bank):
    record = bank.get(patient)
    incoming = None
    for _ in range(architecture.config["recursive_rounds"]):
        for agent in architecture.agents:
            hidden = architecture.tools.recursive_inner(patient, agent, incoming,
                        target_ids=record["plans"][agent["id"]]["ids"])
            incoming = architecture.tools.recursive_outer(agent["id"], hidden)
    last = architecture.agents[-1]
    ids = binary_target(architecture, patient)
    output = architecture.engine.features(messages(patient, architecture.args.task, last["data_access"],
                                               agent=last["id"], incoming="[[FINAL]]"), {"[[FINAL]]": hidden}, target_ids=ids)
    return token_ce(output, ids)


def _precache_latcom_rollouts(architecture, train_loader, rollout_cache, batch_size=4):
    """Pre-compute frozen LatCom sender rollouts in batches for higher GPU utilization and ~4x speed."""
    if hasattr(architecture.model, "_frozen_weight_offloader"):
        return
    patients = [p for batch in train_loader for p in batch]
    if not patients:
        return
    steps = architecture.config["latent_steps"]
    dtype = architecture.engine.bridge.dtype
    with torch.no_grad():
        for agent in architecture.agents:
            aid = agent["id"]
            eligible = [p for p in patients if aid in p["available_modalities"]]
            for start in range(0, len(eligible), batch_size):
                chunk = eligible[start:start + batch_size]
                chats = [
                    messages(p, architecture.args.task, agent["data_access"], agent=aid, instruction=PLAN)
                    for p in chunk
                ]
                output = architecture.engine.features_batch(chats, use_cache=True, need_logits=False)
                step_states = []
                for _ in range(steps):
                    latent = architecture.alignment(output["last"].squeeze(1)).to(dtype=dtype)
                    step_states.append(latent)
                    output = architecture.engine.step_batch(output["cache"], latent, need_logits=False)
                stacked = torch.stack(step_states, dim=1).detach().cpu()  # [B, steps, width]
                for i, patient in enumerate(chunk):
                    key = ("latcom", architecture.args.task, sample_key(patient), aid)
                    rollout_cache[key] = stacked[i]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cached_latcom_rollout(architecture, patient, agent, rollout_cache):
    if rollout_cache is None:
        return architecture.tools.aligned_latent_rollout(patient, agent, architecture.engine, architecture.alignment)[0]
    key = ("latcom", architecture.args.task, sample_key(patient), agent["id"])
    cached = rollout_cache.get(key)
    if cached is None:
        states = architecture.tools.aligned_latent_rollout(patient, agent, architecture.engine, architecture.alignment)[0]
        rollout_cache[key] = states.detach().cpu()
        return states
    return cached.to(device=architecture.engine.device, non_blocking=True)


def latcom_loss(architecture, patient, negative, bank, update, total_updates, backward_scale=None, rollout_cache=None):
    stage1 = architecture.phase == "latcom_stage1"
    record = bank.get(patient)
    agents = [a for a in architecture.agents if a["id"] in patient["available_modalities"]]
    if stage1 and not agents:
        raise ValueError("LatCom has no available source modality for " + sample_key(patient))
    groups = [[a] for a in agents] if stage1 else [agents]
    losses = []
    scalar_losses = []
    for group in groups:
        with torch.no_grad():
            sources = [(a["id"], _cached_latcom_rollout(architecture, patient, a, rollout_cache)) for a in group]
        compressed = architecture.tools.latcom_compress(patient, sources)
        rationale = record["rationales"][group[0]["id"] if stage1 else "all"]
        ids = architecture.engine.tokenizer.encode(rationale + "\nAnswer:", add_special_tokens=False) + binary_target(architecture, patient)
        result = architecture.tools.latcom_receive(patient, compressed, ids)
        task = token_ce(result, ids)
        if not stage1:
            losses.append(task)
            continue
        with torch.no_grad():
            full = torch.cat([value for _, value in sources])
            reference = architecture.tools.latcom_receive(patient, full, ids)
        alignment = js_divergence(result["logits"], reference["logits"].detach())
        alignment = alignment + .3 * (compressed.float().mean(0) - full.float().mean(0)).pow(2).sum()
        del result, reference, compressed, full
        with torch.no_grad():
            wrong = [(a["id"], _cached_latcom_rollout(architecture, negative, a, rollout_cache)) for a in group]
        wrong_compressed = architecture.tools.latcom_compress(patient, wrong)
        wrong_result = architecture.tools.latcom_receive(patient, wrong_compressed, ids)
        wrong_ce = token_ce(wrong_result, ids)
        del wrong_result, wrong_compressed
        # The paper leaves the displayed negative score implicit. This explicit
        # receiver-loss margin is recorded as an implementation choice.
        contrast = F.softplus((task - wrong_ce + .57) / 1.0)
        weights = latcom_stage1_weights(min(update, total_updates-1), total_updates)
        group_loss = task + weights["contrast"] * contrast + weights["alignment"] * alignment
        if backward_scale is not None:
            if not torch.isfinite(group_loss):
                raise RuntimeError("Nonfinite LatCom stage1 group loss at " + sample_key(patient))
            (group_loss * (backward_scale / len(groups))).backward()
            scalar_losses.append(float(group_loss.detach()))
        else:
            losses.append(group_loss)
    if stage1 and backward_scale is not None:
        return torch.tensor(sum(scalar_losses) / len(scalar_losses), device=architecture.engine.device)
    return torch.stack(losses).mean()


def negative_example(patient, batch, dataset, rng):
    """Use a different training stay, including for a final partial batch."""
    candidates = [candidate for candidate in batch if str(candidate["stay_id"]) != str(patient["stay_id"])]
    if candidates:
        return rng.choice(candidates)
    for _ in range(min(1000, len(dataset))):
        candidate = dataset[rng.randrange(len(dataset))]
        if str(candidate["stay_id"]) != str(patient["stay_id"]):
            return candidate
    raise ValueError("A distinct training stay is required for the contrastive negative.")


def stage1_batches(loader, size):
    """Stage 1 has one or more available sources; retain empty-source cases in Stage 2/test."""
    pending = []
    for batch in loader:
        for patient in batch:
            if patient["available_modalities"]:
                pending.append(patient)
            if len(pending) == size:
                yield pending
                pending = []
    if pending:
        yield pending


@torch.no_grad()
def clip_grad_norm_safe(parameters, max_norm, error_if_nonfinite=True):
    """Exact L2 grad clipping in FP32, chunking tensors >268M elements to avoid PyTorch 32-bit CUDA indexing bugs."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    sq_sum = 0.0
    chunk = 1 << 28
    for g in grads:
        flat = g.detach().reshape(-1)
        if flat.numel() <= chunk:
            n = float(torch.linalg.vector_norm(flat.float(), 2.0).item())
            sq_sum += n * n
        else:
            for start in range(0, flat.numel(), chunk):
                n = float(torch.linalg.vector_norm(flat[start:start + chunk].float(), 2.0).item())
                sq_sum += n * n
    total_norm = math.sqrt(sq_sum)
    if error_if_nonfinite and not math.isfinite(total_norm):
        raise RuntimeError(
            "The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped."
        )
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for g in grads:
            flat = g.reshape(-1)
            if flat.numel() <= chunk:
                g.mul_(clip_coef)
            else:
                for start in range(0, flat.numel(), chunk):
                    flat[start:start + chunk].mul_(clip_coef)
    return torch.tensor(total_norm)


def audit_gradients(architecture):
    """Require every trained component family to receive a real gradient."""
    if architecture.method == "interlat":
        groups = {"receiver": list(architecture.model.parameters()),
                  "communication_adapter": [p for name, p in architecture.blocks["interlat"].named_parameters()
                                            if not name.startswith("base_model.")]}
        frozen = architecture.sender.model
    elif architecture.method == "latcom":
        groups = {"compressor_backbone": list(architecture.compressor.model.model.parameters()),
                  "slots": list(architecture.blocks["slots"].parameters())}
        frozen = architecture.model
    else:
        kind = "inner" if architecture.phase == "recursive_inner" else "outer"
        groups = {kind + "_" + name: list(module.parameters()) for name, module in architecture.blocks[kind].items()}
        frozen = architecture.model
    result = {}
    for name, parameters in groups.items():
        result[name] = any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in parameters)
        if not result[name]:
            raise RuntimeError("No nonzero gradient reached baseline component " + name)
    if any(p.requires_grad or p.grad is not None for p in frozen.parameters()):
        raise RuntimeError("A frozen baseline backbone acquired trainable weights or gradients.")
    return result


def save_checkpoint(architecture, root, metadata, epoch, score):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in architecture.blocks.state_dict().items()
             if not key.startswith("interlat.base_model.")}
    torch.save(state, root / "adapters.pt")
    model_path = None
    if architecture.method in {"interlat", "latcom"}:
        trained = architecture.model if architecture.method == "interlat" else architecture.compressor.model
        model_path = root / "model"
        trained.save_pretrained(model_path, safe_serialization=True, max_shard_size="4GB")
        processor = architecture.processor if architecture.method == "interlat" else architecture.compressor.processor
        processor.save_pretrained(model_path)
    args = architecture.args
    value = {"status": "completed", "protocol": "clinical_latent_baselines_v1", "method": architecture.method,
             "phase": architecture.phase, "card_signature": signature(architecture.system_card),
             "model_id": args.model_id, "task": args.task, "dataset": args.dataset,
             "cohort": getattr(args, "cohort", None), "seed": args.seed,
             "epoch": epoch, "validation_auroc": score, "metadata": metadata,
             "adapter_path": "adapters.pt", "model_path": "model" if model_path else None}
    save_json(root / "baseline_checkpoint.json", value)


def baseline_update_budget(settings, eligible_examples, batch_size):
    """Native max_updates overrides epoch count and repeats complete data passes."""
    per_epoch = math.ceil(math.ceil(eligible_examples / batch_size) / settings["gradient_accumulation_steps"])
    if per_epoch < 1:
        raise ValueError("Baseline training requires nonempty batches.")
    fixed = settings.get("max_updates")
    planned = fixed or per_epoch * settings["epochs"]
    epochs = math.ceil(planned / per_epoch) if fixed else settings["epochs"]
    return planned, epochs


def _validate_baseline(architecture, val_loader, task, val_cache):
    """Run exact baseline validation, caching frozen sender rollouts and suspending CPU offload during eval."""
    from contextlib import nullcontext
    no_id, yes_id = architecture.engine.no_id, architecture.engine.yes_id
    if architecture.method == "interlat" or (
        architecture.method == "latcom" and hasattr(architecture.model, "_frozen_weight_offloader")
    ):
        cleaned = [
            (
                sample_key(patient),
                int(patient["labels"][LABEL_KEYS[task]]),
                {k: v for k, v in patient.items() if k not in {"labels", "ground_truth", "label"}},
            )
            for batch in val_loader
            for patient in batch
        ]
        if architecture.method == "interlat":
            if not val_cache:
                offloader = getattr(architecture.sender.model, "_frozen_weight_offloader", None)
                ctx = (
                    offloader.suspend_for_eval(architecture.model, architecture.blocks)
                    if offloader is not None
                    else nullcontext()
                )
                with ctx:
                    for key, _, clean in cleaned:
                        architecture.tools.begin(clean)
                        val_cache[key] = [
                            architecture.tools.interlat_send(clean, agent)[0].detach().cpu()
                            for agent in architecture.agents
                        ]
            labels, probabilities, seen = [], [], set()
            for key, label, clean in cleaned:
                if key in seen:
                    raise RuntimeError("Baseline validation sample identity changed.")
                seen.add(key)
                architecture.tools.begin(clean)
                latent = [tensor.to(device=architecture.engine.device, non_blocking=True) for tensor in val_cache[key]]
                output = architecture.tools.interlat_receive(clean, torch.cat(latent))
                probability = float(output["logits"][-1][[no_id, yes_id]].softmax(-1)[1])
                if not 0 <= probability <= 1:
                    raise RuntimeError("Invalid baseline probability.")
                labels.append(label)
                probabilities.append(probability)
            return labels, probabilities, seen

        offloader = architecture.model._frozen_weight_offloader
        if not val_cache:
            with offloader.suspend_for_eval(architecture.compressor.model, architecture.blocks):
                for key, _, clean in cleaned:
                    architecture.tools.begin(clean)
                    val_cache[key] = [
                        (
                            agent["id"],
                            architecture.tools.aligned_latent_rollout(
                                clean, agent, architecture.engine, architecture.alignment
                            )[0].detach().cpu(),
                        )
                        for agent in architecture.agents
                        if agent["id"] in clean["available_modalities"]
                    ]
        compressed_by_key = {}
        for key, _, clean in cleaned:
            architecture.tools.begin(clean)
            latents = [
                (aid, tensor.to(device=architecture.compressor.device, non_blocking=True))
                for aid, tensor in val_cache[key]
            ]
            compressed_by_key[key] = architecture.tools.latcom_compress(clean, latents).detach().cpu()
        labels, probabilities, seen = [], [], set()
        with offloader.suspend_for_eval(architecture.compressor.model, architecture.blocks):
            for key, label, clean in cleaned:
                if key in seen:
                    raise RuntimeError("Baseline validation sample identity changed.")
                seen.add(key)
                architecture.tools.begin(clean)
                output = architecture.tools.latcom_receive(
                    clean, compressed_by_key[key].to(device=architecture.engine.device, non_blocking=True)
                )
                probability = float(output["logits"][-1][[no_id, yes_id]].softmax(-1)[1])
                if not 0 <= probability <= 1:
                    raise RuntimeError("Invalid baseline probability.")
                labels.append(label)
                probabilities.append(probability)
        return labels, probabilities, seen

    labels, probabilities, seen = [], [], set()
    for batch in val_loader:
        rows = architecture.predict_batch(batch)
        if len(rows) != len(batch):
            raise RuntimeError("Baseline validation lost an example.")
        for patient, row in zip(batch, rows):
            key = sample_key(patient)
            if row["sample_id"] != key or key in seen:
                raise RuntimeError("Baseline validation sample identity changed.")
            seen.add(key)
            labels.append(patient["labels"][LABEL_KEYS[task]])
            probabilities.append(row["predictions"][PROBABILITY_KEYS[task]])
    return labels, probabilities, seen


def train_baseline(args, architecture, train_loader, val_loader, wandb_run):
    import shutil
    if not len(train_loader.dataset) or not len(val_loader.dataset):
        raise ValueError("Baseline training requires nonempty train and validation cohorts.")
    phase = architecture.phase
    allowed_initial = {"recursive_outer": "recursive_inner", "latcom_stage2": "latcom_stage1"}
    allowed_phases = {allowed_initial[phase]} if phase in allowed_initial else set()
    if args.resume_from_checkpoint:
        allowed_phases.add(phase)
    if phase in allowed_initial and (not architecture.saved or architecture.saved["phase"] not in allowed_phases):
        raise ValueError("This phase requires the completed " + allowed_initial[phase] + " checkpoint.")
    if not args.baseline_targets:
        raise ValueError("Baseline training requires the completed shared training targets.")
    bank = TargetBank(args.baseline_targets, training_identity(args, train_loader))
    teacher = architecture.sender if architecture.method == "interlat" else architecture.engine
    if teacher.bridge.provenance()["resolved_revision"] != bank.manifest["teacher_provenance"]["resolved_revision"]:
        raise ValueError("The frozen sender revision differs from target preparation.")
    settings = architecture.system_card["training"][phase]
    parameters = architecture.trainable_parameters()
    if not parameters:
        raise ValueError("The selected training phase has no trainable parameters.")
    full_backbone = phase in {"interlat", "latcom_stage1", "latcom_stage2"}
    optimizer_type = FP32MasterAdamW if full_backbone else torch.optim.AdamW
    optimizer = optimizer_type(parameters, lr=settings["learning_rate"],
                                 betas=tuple(settings.get("betas", [.9, .999])),
                                 eps=1e-8, weight_decay=settings.get("weight_decay", 0.0))
    accumulation = settings["gradient_accumulation_steps"]
    eligible = bank.manifest["stage1_eligible_examples"] if phase == "latcom_stage1" else len(train_loader.dataset)
    if not eligible:
        raise ValueError("This training phase has no eligible examples.")
    planned, training_epochs = baseline_update_budget(settings, eligible, args.batch_size)
    warmup = settings.get("warmup_steps", int(settings.get("warmup_ratio", .03) * planned))
    def schedule(step):
        if step < warmup:
            return step / max(1, warmup)
        fraction = min(1, (step-warmup) / max(1, planned-warmup))
        return 1-fraction if settings.get("scheduler") == "linear" else .5 * (1 + math.cos(math.pi * fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    metadata = {"training_method": architecture.method, "phase": phase, "train_target": phase,
                "num_train_samples": len(train_loader.dataset), "num_val_samples": len(val_loader.dataset),
                "trainable_parameters": sum(p.numel() for p in parameters), "settings": settings,
                "target_database_sha256": bank.manifest["database_sha256"], "patient_microbatch": 1,
                "logical_batch_size": args.batch_size, "gradient_accumulation_steps": accumulation,
                "optimizer_precision": "BF16 forward weights; GPU-chunked CPU FP32 master weights and moments" if full_backbone else "BF16 adapters and AdamW states; FP32 loss calculations",
                "partial_batches_retained": True, "optimizer_resume_supported": True,
                "phase_eligible_examples": eligible, "phase_ineligible_no_available_source": len(train_loader.dataset)-eligible,
                "planned_optimizer_updates": planned, "maximum_data_passes": training_epochs,
                "native_backbone": architecture.engine.bridge.provenance(), "clinical_adaptations": architecture.system_card["provenance"]}
    metadata["learned_parameters"] = sum(p.numel() for p in architecture.blocks.parameters())
    if phase == "recursive_inner":
        metadata["learned_parameters"] = sum(p.numel() for p in architecture.blocks["inner"].parameters())
    if architecture.compressor is not None:
        metadata["learned_parameters"] += sum(p.numel() for p in architecture.compressor.model.model.parameters())
    root = Path(args.output_dir)
    if (root / "training_summary.json").exists():
        raise FileExistsError("Existing training output was preserved.")
    best, stale, updates, rng = -math.inf, 0, 0, random.Random(args.seed)
    start_epoch = 1
    if args.resume_from_checkpoint:
        resume_dir = Path(args.resume_from_checkpoint).expanduser().resolve()
        resume_file = resume_dir / "resume_state.pt"
        if not resume_file.is_file():
            raise FileNotFoundError(f"Missing baseline resume state: {resume_file}")
        saved_state = torch.load(resume_file, map_location="cpu", weights_only=False)
        start_epoch = int(saved_state["epoch"]) + 1
        updates = int(saved_state["updates"])
        best = float(saved_state["best"])
        stale = int(saved_state["stale"])
        scheduler.load_state_dict(saved_state["scheduler"])
        rng.setstate(saved_state["rng"])
        if saved_state.get("optimizer") is not None and not full_backbone:
            optimizer.load_state_dict(saved_state["optimizer"])
        if (resume_dir / "best").is_dir() and not (root / "best").exists():
            shutil.copytree(resume_dir / "best", root / "best")
        if (resume_dir / "history.jsonl").is_file() and not (root / "history.jsonl").exists():
            shutil.copy2(resume_dir / "history.jsonl", root / "history.jsonl")
        metadata["resumed_from"] = str(resume_dir)
        metadata["resumed_start_epoch"] = start_epoch
        print(json.dumps({"phase": phase, "resumed_from": str(resume_dir), "start_epoch": start_epoch,
                          "updates": updates, "best": best, "stale": stale}), flush=True)
    save_json(root / "training_metadata.json", metadata)
    rollout_cache = {}
    val_cache = {}
    try:
        if phase in {"latcom_stage1", "latcom_stage2"}:
            _precache_latcom_rollouts(architecture, train_loader, rollout_cache, batch_size=4)
        for epoch in range(start_epoch, training_epochs+1):
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            architecture.train()
            total_loss, examples = 0.0, 0
            iterator = iter(stage1_batches(train_loader, args.batch_size) if phase == "latcom_stage1" else train_loader)
            while True:
                group = list(itertools.islice(iterator, accumulation))
                if not group:
                    break
                count = sum(len(batch) for batch in group)
                negative_pool = [patient for batch in group for patient in batch]
                optimizer.zero_grad(set_to_none=True)
                for batch in group:
                    for patient in batch:
                        architecture.tools.begin(patient)
                        negative = negative_example(patient, negative_pool, train_loader.dataset, rng) if phase in {"interlat", "latcom_stage1"} else None
                        if phase == "interlat":
                            loss = interlat_loss(architecture, patient, negative, bank, rollout_cache=rollout_cache)
                        elif phase == "recursive_inner":
                            loss = recursive_inner_loss(architecture, patient, bank)
                        elif phase == "recursive_outer":
                            loss = recursive_outer_loss(architecture, patient, bank)
                        elif phase == "latcom_stage1":
                            loss = latcom_loss(architecture, patient, negative, bank, updates, planned, backward_scale=1.0 / count, rollout_cache=rollout_cache)
                        else:
                            loss = latcom_loss(architecture, patient, negative, bank, updates, planned, rollout_cache=rollout_cache)
                        if not torch.isfinite(loss):
                            raise RuntimeError("Nonfinite baseline loss at " + sample_key(patient))
                        if phase != "latcom_stage1":
                            (loss / count).backward()
                        total_loss += float(loss.detach()); examples += 1
                if not any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in parameters):
                    raise RuntimeError("The training phase produced no nonzero parameter gradient.")
                if updates == 0:
                    metadata["first_update_gradient_families"] = audit_gradients(architecture)
                    save_json(root / "training_metadata.json", metadata)
                norm = clip_grad_norm_safe(parameters, settings.get("max_grad_norm", 1.0), error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); updates += 1
                if wandb_run is not None:
                    wandb_run.log({"train/mean_loss": total_loss/examples, "train/updates": updates, "train/gradient_norm": float(norm)})
                if updates >= planned:
                    break
            optimizer.zero_grad(set_to_none=True)
            architecture.eval()
            if phase == "recursive_inner":
                # Official inner training is a warm start, not an end task predictor.
                score, selection = None, -total_loss / examples
            else:
                with torch.no_grad():
                    labels, probabilities, seen = _validate_baseline(architecture, val_loader, args.task, val_cache)
                if len(seen) != len(val_loader.dataset) or set(labels) != {0, 1}:
                    raise ValueError("Complete validation with both classes is required.")
                score = selection = float(roc_auc_score(labels, probabilities))
            improved = selection > best
            if improved:
                best, stale = selection, 0
                save_checkpoint(architecture, root / "best", metadata, epoch, score)
            else:
                stale += 1
            record = {"epoch": epoch, "mean_training_loss": total_loss/examples, "validation_auroc": score,
                      "updates": updates, "train_examples": examples, "improved": improved}
            with (root / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps({"phase": phase, **record}), flush=True)
            patience = settings.get("early_stopping_patience", 0)
            finished = epoch >= training_epochs or updates >= planned or (not settings.get("max_updates") and patience and stale >= patience)
            if not finished and training_epochs > 1:
                last_tmp = root / ".last_tmp"
                if last_tmp.exists():
                    shutil.rmtree(last_tmp)
                save_checkpoint(architecture, last_tmp, metadata, epoch, score)
                if (root / "last").exists():
                    shutil.rmtree(root / "last")
                last_tmp.rename(root / "last")
                state_tmp = root / f".resume_state.{uuid4().hex}.tmp"
                torch.save({"epoch": epoch, "updates": updates, "best": best, "stale": stale,
                            "scheduler": scheduler.state_dict(), "rng": rng.getstate(),
                            "optimizer": None if full_backbone else optimizer.state_dict()}, state_tmp)
                os.replace(state_tmp, root / "resume_state.pt")
            if finished:
                break
        if (root / "last").exists():
            shutil.rmtree(root / "last", ignore_errors=True)
        if (root / "resume_state.pt").exists():
            (root / "resume_state.pt").unlink(missing_ok=True)
        save_json(root / "training_summary.json", {"status": "completed", "phase": phase,
                    "checkpoint": str((root / "best/baseline_checkpoint.json").resolve()), "metadata": metadata,
                    "updates": updates, "best_validation_auroc": best if phase != "recursive_inner" else None,
                    "inner_selection": "training alignment loss" if phase == "recursive_inner" else None})
    except Exception as error:
        save_json(root / "training_failure.json", {"phase": phase, "updates": updates,
                    "error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        rollout_cache.clear()
        val_cache.clear()
        bank.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select a latent checkpoint using validation only.")
    parser.add_argument("command", choices=["select"])
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-trials", type=int, default=5)
    options = parser.parse_args()
    select_best(options.runs_root, options.output, options.expected_trials)
