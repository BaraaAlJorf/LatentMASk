"""Supervised information-flow training and validation-only trial selection."""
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
from data_utils import LABEL_KEYS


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


def read_checkpoint(value):
    path = checkpoint_path(value)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("protocol") != "latent_information_flow_v1":
        raise ValueError(f"Not a supported latent checkpoint: {path}")
    return saved


def load_training_metadata(args):
    value = getattr(args, "latent_checkpoint", None) or getattr(args, "resume_from_checkpoint", None)
    if value:
        return read_checkpoint(value)["metadata"]
    raise ValueError("This source snapshot has no agent SFT trainer. Supply a latent checkpoint for latent provenance.")


def _attach_labels(rows, batch):
    for row, patient in zip(rows, batch):
        row["ground_truth"] = dict(patient["labels"])
    return rows


def _targets(args, batch, device):
    key = LABEL_KEYS[args.task]
    return torch.tensor([p["labels"][key] for p in batch], device=device, dtype=torch.long)


def _metric_rows(rows):
    fields = {"stay_id", "sample_id", "task", "ground_truth", "predictions", "agent_probabilities",
              "predictor_ids", "predictor_weights", "aggregation", "prediction_available", "complete_case"}
    return [{key: value for key, value in row.items() if key in fields} for row in rows]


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


def _identity(args, architecture):
    from latent import card_signature
    root = Path(args.output_dir)
    cohorts = {split: json.loads((root / "cohorts" / f"{split}.json").read_text()) for split in ("train", "val")}
    return {"card_signature": card_signature(architecture.system_card),
        "backbone": architecture.bridge.provenance(), "task": args.task,
        "dataset": args.dataset, "seed": args.seed,
        "cohorts": {key: {field: value[field] for field in ("source_sha256", "stay_ids_sha256", "selected_stays")}
                    for key, value in cohorts.items()}}


def train(args, architecture, train_loader, val_loader, wandb_run):
    if args.dataset == "critical_mm":
        return train_native(args, architecture, train_loader, val_loader, wandb_run)
    if architecture.system_card["execution_mode"] != "latent" or args.training_method != "latent":
        raise ValueError("The new trainer requires a latent card and --training_method latent. Existing text inference remains supported.")
    if hasattr(architecture, "prepare_training"):
        architecture.prepare_training({"train": train_loader, "val": val_loader})
    ce_only = architecture.config.get("objective") == "cross_entropy"
    if ce_only and args.weight_decay != 0:
        raise ValueError("CE-only ablations require --weight_decay 0.")
    if args.prepare_latent_cache:
        # Validate a real backward path once before releasing five training jobs.
        probe = next(iter(train_loader))[:2]
        print("Running real Qwen gradient smoke test on two training stays...", flush=True)
        architecture.train()
        check = architecture.forward_batch(probe, record=False)
        F.nll_loss(check["log_probabilities"], _targets(args, probe, architecture.bridge.device)).backward()
        gradients = {name: (None if p.grad is None else float(p.grad.norm()))
                     for name, p in architecture.blocks.named_parameters()}
        if not any(value is not None and math.isfinite(value) and value > 0 for value in gradients.values()):
            raise RuntimeError("The real-backbone gradient smoke test failed.")
        if any(p.grad is not None for p in architecture.model.parameters()):
            raise RuntimeError("The gradient smoke test updated frozen backbone gradients.")
        save_json(Path(args.output_dir) / "gradient_smoke_test.json", gradients)
        print("Real Qwen gradient smoke test passed. Preparing full train/val cache...", flush=True)
        architecture.blocks.zero_grad(set_to_none=True)
        del check
        counts = architecture.prepare_cache({"train": train_loader, "val": val_loader})
        save_json(Path(args.output_dir) / "cache_preparation.json", counts)
        print(json.dumps({"cache_prepared": counts, "cache_dir": str(architecture.cache_dir)}), flush=True)
        return counts
    if args.selection_metric != "auroc":
        raise ValueError("This experiment selects checkpoints using full validation AUROC.")
    if args.optimizer.lower() != "adamw" or args.lr_scheduler not in {"linear", "cosine", "constant"}:
        raise ValueError("Supported optimizer: adamw; schedules: linear, cosine, constant.")
    root = Path(args.output_dir)
    identity = _identity(args, architecture)
    parameters = list(architecture.blocks.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    planned_updates = updates_per_epoch * args.epochs
    warmup = int(planned_updates * args.warmup_ratio)

    def rate(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1, max(0, (step - warmup) / max(1, planned_updates - warmup)))
        return 1 if args.lr_scheduler == "constant" else (1 - progress if args.lr_scheduler == "linear"
            else 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    best_auc, best_epoch, stale, update, start_epoch = -math.inf, 0, 0, 0, 1
    if args.resume_from_checkpoint:
        saved = read_checkpoint(args.resume_from_checkpoint)
        if saved["identity"] != identity:
            raise ValueError("Resume requires the same card, backbone, task, seed and train/val cohorts.")
        for name in ("learning_rate", "batch_size", "gradient_accumulation_steps"):
            if saved["metadata"][name] != getattr(args, name):
                raise ValueError(f"Resume cannot silently change {name}.")
        architecture.blocks.load_state_dict(saved["blocks"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = saved["epoch"] + 1
        best_auc, best_epoch, stale, update = saved["best_auc"], saved["best_epoch"], saved["stale_epochs"], saved["optimizer_updates"]
        torch.set_rng_state(saved["rng"]["torch"])
        if torch.cuda.is_available() and saved["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        random.setstate(saved["rng"]["python"])
        train_loader.generator.set_state(saved["rng"]["loader"])
        previous_best = checkpoint_path(args.resume_from_checkpoint).parent / "best.pt"
        if not previous_best.exists():
            raise ValueError("Resume requires the previous best.pt next to last.pt.")
        if previous_best.resolve() != (root / "best.pt").resolve():
            import shutil
            shutil.copy2(previous_best, root / "best.pt")
    best_auc_for_patience = saved.get("patience_best_auc", best_auc) if args.resume_from_checkpoint else best_auc
    key = LABEL_KEYS[args.task]
    val_classes = {record["labels"][key] for record in val_loader.dataset.records}
    if val_classes != {0, 1}:
        raise ValueError("Validation AUROC needs both outcome classes. Select a larger validation cohort.")
    gradients_checked = False
    metadata = {"training_method": "latent", "train_target": "information_blocks",
        "agent_weights_frozen": True, "num_train_samples": len(train_loader.dataset),
        "num_val_samples": len(val_loader.dataset), "learning_rate": args.learning_rate,
        "epochs": args.epochs, "early_stopping_patience": args.early_stopping_patience,
        "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "selection_metric": "full/aggregate/auroc", "seed": args.seed,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "optimizer": args.optimizer, "weight_decay": args.weight_decay,
        "lr_scheduler": args.lr_scheduler, "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm, "gradient_checkpointing": args.gradient_checkpointing,
        "adapter_method": None, "lora_rank": None, "lora_alpha": None}
    if ce_only:
        metadata.update(objective="cross_entropy", variant=architecture.config.get("variant", "continuous_tools"),
                        communication_hops=architecture.config["max_depth"])
    print(json.dumps({"training_stays": len(train_loader.dataset), "validation_stays": len(val_loader.dataset),
        "maximum_epochs": args.epochs, "patience": args.early_stopping_patience,
        "updates_per_epoch": updates_per_epoch, "trainable_parameters": metadata["trainable_parameters"]}), flush=True)
    save_json(root / "training_metadata.json", metadata)
    save_json(root / "training_identity.json", identity)
    wandb_run.summary["train_metric_protocol"] = "Online predictions collected during updates; no extra training-data inference pass."
    if hasattr(wandb_run, "define_metric"):
        wandb_run.define_metric("batch_step")
        wandb_run.define_metric("epoch")
        wandb_run.define_metric("train_batch/*", step_metric="batch_step")
        wandb_run.define_metric("train/*", step_metric="epoch")
        wandb_run.define_metric("val/*", step_metric="epoch")
        wandb_run.define_metric("optimizer/*", step_metric="optimizer/updates")
    last_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            architecture.train()
            architecture.set_trace_phase(f"training/epoch_{epoch:02d}")
            optimizer.zero_grad(set_to_none=True)
            train_sum, train_count = 0.0, 0
            train_total, train_reg = 0.0, {name: 0.0 for name in ("data", "overlap", "balance", "communication")}
            train_predictions = []
            group_stays = 0
            with (architecture.trace_dir / "traces.jsonl").open("w") as traces:
                progress = tqdm(train_loader, desc=f"Train epoch {epoch}/{args.epochs}", unit="batch")
                for batch_number, batch in enumerate(progress, 1):
                    output = architecture.forward_batch(batch)
                    targets = _targets(args, batch, architecture.bridge.device)
                    cross_entropy = F.nll_loss(output["log_probabilities"], targets)
                    loss = cross_entropy if ce_only else cross_entropy + output["regularization"]
                    if not torch.isfinite(loss):
                        raise RuntimeError("Training loss is nonfinite.")
                    # Accumulate sums; divide gradients by the actual stay count,
                    # including a short final batch or accumulation group.
                    (loss * len(batch)).backward()
                    group_stays += len(batch)
                    for row in _attach_labels(output["results"], batch):
                        traces.write(json.dumps(row, allow_nan=False) + "\n")
                    train_predictions.extend(_metric_rows(output["results"]))
                    traces.flush()
                    train_sum += float(cross_entropy.detach()) * len(batch)
                    train_total += float(loss.detach()) * len(batch)
                    for name, value in output["regularizers"].items():
                        train_reg[name] += float(value.detach()) * len(batch)
                    train_count += len(batch)
                    if batch_number % args.gradient_accumulation_steps == 0 or batch_number == len(train_loader):
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad.div_(group_stays)
                        norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
                        if not gradients_checked:
                            gradient_map = {name: (None if p.grad is None else float(p.grad.norm()))
                                            for name, p in architecture.blocks.named_parameters()}
                            if not any(value is not None and value > 0 for value in gradient_map.values()):
                                raise RuntimeError("No gradient reached the information blocks.")
                            if any(p.grad is not None for p in architecture.model.parameters()):
                                raise RuntimeError("Frozen backbone unexpectedly accumulated parameter gradients.")
                            save_json(root / "first_batch_gradients.json", gradient_map)
                            gradients_checked = True
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        group_stays = 0
                        update += 1
                        wandb_run.log({"optimizer/updates": update, "optimizer/lr": scheduler.get_last_lr()[0],
                            "optimizer/gradient_norm": float(norm), "epoch": epoch})
                    wandb_run.log({"batch_step": (epoch - 1) * len(train_loader) + batch_number,
                        "epoch": epoch, "train_batch/cross_entropy": float(cross_entropy.detach()),
                        "train_batch/total_loss": float(loss.detach()),
                        "train_batch/regularization_total": float(output["regularization"].detach()),
                        "train_batch/stays_seen_this_epoch": train_count,
                        **{f"train_batch/regularizer_{name}": float(value.detach())
                           for name, value in output["regularizers"].items()}})
                    progress.set_postfix(ce=f"{float(cross_entropy.detach()):.4f}", updates=update)
                    del output, loss, cross_entropy
            architecture.eval()
            architecture.set_trace_phase(f"validation/epoch_{epoch:02d}")
            probabilities, labels, val_loss_sum, val_count = [], [], 0.0, 0
            val_total, val_reg = 0.0, {name: 0.0 for name in ("data", "overlap", "balance", "communication")}
            val_predictions = []
            with torch.no_grad(), (architecture.trace_dir / "predictions.jsonl").open("w") as predictions:
                for batch in tqdm(val_loader, desc=f"Validate epoch {epoch}", unit="batch"):
                    output = architecture.forward_batch(batch)
                    targets = _targets(args, batch, architecture.bridge.device)
                    val_loss_sum += float(F.nll_loss(output["log_probabilities"], targets, reduction="sum"))
                    val_total += float(F.nll_loss(output["log_probabilities"], targets) + (0 if ce_only else output["regularization"])) * len(batch)
                    for name, value in output["regularizers"].items():
                        val_reg[name] += float(value) * len(batch)
                    val_count += len(batch)
                    probabilities.extend(output["probabilities"].cpu().tolist())
                    labels.extend(targets.cpu().tolist())
                    for row in _attach_labels(output["results"], batch):
                        predictions.write(json.dumps(row, allow_nan=False) + "\n")
                    val_predictions.extend(_metric_rows(output["results"]))
                    predictions.flush()
            auc = float(roc_auc_score(labels, probabilities))
            train_metrics = _epoch_metrics(train_predictions, args.task, args.ece_bins)
            val_metrics = _epoch_metrics(val_predictions, args.task, args.ece_bins)
            save_json(architecture.trace_dir / "epoch_metrics.json", {"epoch": epoch,
                "train": train_metrics, "val": val_metrics,
                "train_metric_protocol": "online predictions during optimizer updates"})
            improved = auc > best_auc
            patience_improved = auc > best_auc_for_patience + args.early_stopping_min_delta
            if improved:
                best_auc, best_epoch = auc, epoch
            if patience_improved:
                best_auc_for_patience, stale = auc, 0
            else:
                stale += 1
            last_epoch = epoch
            record = {"epoch": epoch, "optimizer_updates": update, "train_cross_entropy": train_sum / train_count,
                "validation_auroc": auc, "validation_cross_entropy": val_loss_sum / val_count,
                "best_validation_auroc": best_auc, "best_epoch": best_epoch,
                "epochs_without_improvement": stale, "train_stays": train_count, "validation_stays": val_count,
                "train_metrics": train_metrics, "validation_metrics": val_metrics}
            with (root / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
            checkpoint = {"protocol": "latent_information_flow_v1", "blocks": architecture.blocks.state_dict(),
                "card": architecture.system_card, "card_signature": identity["card_signature"],
                "backbone": identity["backbone"], "identity": identity,
                "metadata": {**metadata, "checkpoint_epoch": epoch, "best_epoch": best_epoch},
                "epoch": epoch, "best_auc": best_auc, "best_epoch": best_epoch, "stale_epochs": stale,
                "patience_best_auc": best_auc_for_patience,
                "optimizer_updates": update, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "loader": train_loader.generator.get_state()}}
            for filename in (["best.pt", "last.pt"] if improved else ["last.pt"]):
                temporary = root / f".{filename}.{uuid4().hex}.tmp"
                torch.save(checkpoint, temporary)
                os.replace(temporary, root / filename)
            save_json(root / "best_checkpoint.json", {"checkpoint": str((root / "best.pt").resolve()),
                "epoch": best_epoch, "validation_auroc": best_auc, "learning_rate": args.learning_rate})
            wandb_run.log({"epoch": epoch, "train/cross_entropy": train_sum / train_count,
                "train/total_loss": train_total / train_count, "val/total_loss": val_total / val_count,
                "val/cross_entropy": val_loss_sum / val_count,
                **{f"train/regularizer_{name}": value / train_count for name, value in train_reg.items()},
                **{f"val/regularizer_{name}": value / val_count for name, value in val_reg.items()},
                **{f"train/{name}": value for name, value in train_metrics.items() if value is not None},
                **{f"val/{name}": value for name, value in val_metrics.items() if value is not None},
                "val/best_auroc": best_auc, "val/stale_epochs": stale,
                "val/early_stop_triggered": bool(args.early_stopping_patience and stale >= args.early_stopping_patience),
                "optimizer/updates": update})
            print(json.dumps(record), flush=True)
            if args.early_stopping_patience and stale >= args.early_stopping_patience:
                break
        summary = {"status": "completed", "last_epoch": last_epoch, "best_epoch": best_epoch,
            "best_validation_auroc": best_auc, "learning_rate": args.learning_rate,
            "checkpoint": str((root / "best.pt").resolve()), "identity": identity,
            "training_metadata": metadata}
        save_json(root / "training_summary.json", summary)
        wandb_run.summary.update({"best_validation_auroc": best_auc, "best_epoch": best_epoch,
            "optimizer_updates": update, "best_checkpoint": str((root / "best.pt").resolve()),
            "training_stays": len(train_loader.dataset), "validation_stays": len(val_loader.dataset)})
        return summary
    except Exception as error:
        save_json(root / "training_failure.json", {"last_completed_epoch": last_epoch,
            "error_type": type(error).__name__, "error": str(error)})
        raise


def train_native(args, architecture, train_loader, val_loader, wandb_run):
    """Full native cohorts, compact metrics, and resumable batch checkpoints."""
    from evaluation import PredictionBuffer
    from latent import card_signature
    if args.training_method != "latent" or architecture.config.get("objective") != "cross_entropy" or args.weight_decay != 0:
        raise ValueError("Native training requires the supplied CE-only latent cards with zero weight decay.")
    if args.prepare_latent_cache:
        raise ValueError("Native data are read directly. Do not prepare persistent feature caches.")
    if args.selection_metric != "auroc" or args.optimizer.lower() != "adamw":
        raise ValueError("Native experiments select full validation AUROC and use AdamW.")
    if val_loader.dataset.label_classes != {0, 1}:
        raise ValueError("The selected validation examples need both classes for AUROC.")
    root = Path(args.output_dir)
    identity = {"card_signature": card_signature(architecture.system_card),
        "backbone": architecture.bridge.provenance(), "dataset": args.dataset,
        "cohort": args.cohort, "task": args.task, "seed": args.seed, "cv_rep": args.cv_rep,
        "fold": args.fold, "history_hours": args.hourly_history_hours,
        "cohorts": {"train": train_loader.dataset.provenance, "val": val_loader.dataset.provenance}}
    saved = read_checkpoint(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    if saved and saved.get("identity") != identity:
        raise ValueError("Resume requires identical native data, selected examples, card, task, fold, history and seed.")
    if saved and architecture.config.get("variant") == "static_masks":
        architecture._initialize_static(saved["blocks"]["data_logits"].shape[1], saved["blocks"]["edge_logits"].shape[1])
    elif not saved and hasattr(architecture, "prepare_training"):
        architecture.prepare_training({"train": train_loader, "val": val_loader})
    parameters = list(architecture.blocks.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.)
    batches = math.ceil(len(train_loader.dataset) / args.batch_size)
    updates_per_epoch = math.ceil(batches / args.gradient_accumulation_steps)
    planned = updates_per_epoch * args.epochs
    warmup = int(planned * args.warmup_ratio)

    def rate(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        fraction = min(1., max(0., (step - warmup) / max(1, planned - warmup)))
        if args.lr_scheduler == "constant":
            return 1.
        if args.lr_scheduler == "cosine":
            return .5 * (1 + math.cos(math.pi * fraction))
        if args.lr_scheduler != "linear":
            raise ValueError("Unsupported native learning-rate schedule.")
        return 1 - fraction

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    predictors = [agent["id"] for agent in architecture.system_card["agents"] if "predict" in agent["tools"]]
    best_auc, patience_auc, best_epoch, stale, update = -math.inf, -math.inf, 0, 0, 0
    start_epoch, resume = 1, None
    if saved:
        for name in ("learning_rate", "batch_size", "gradient_accumulation_steps", "epochs", "lr_scheduler", "warmup_ratio"):
            if saved["metadata"][name] != getattr(args, name):
                raise ValueError(f"Resume cannot change {name}.")
        architecture.blocks.load_state_dict(saved["blocks"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best_auc, patience_auc = saved["best_auc"], saved["patience_best_auc"]
        best_epoch, stale, update = saved["best_epoch"], saved["stale_epochs"], saved["optimizer_updates"]
        resume = saved["native_progress"]
        start_epoch = resume["epoch"] + (resume["phase"] == "epoch_complete")
        torch.set_rng_state(saved["rng"]["torch"])
        if torch.cuda.is_available() and saved["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        random.setstate(saved["rng"]["python"])
        previous_best = checkpoint_path(args.resume_from_checkpoint).parent / "best.pt"
        if best_epoch and not previous_best.exists():
            raise ValueError("A resumed run with a completed best epoch needs its best.pt next to last.pt.")
        if previous_best.exists() and previous_best.resolve() != (root / "best.pt").resolve():
            import shutil
            shutil.copy2(previous_best, root / "best.pt")
    metadata = {"training_method": "latent", "train_target": "information_blocks",
        "agent_weights_frozen": True, "objective": "cross_entropy", "sample_unit": "prediction_example",
        "num_train_samples": len(train_loader.dataset), "num_val_samples": len(val_loader.dataset),
        "learning_rate": args.learning_rate, "epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience, "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps, "weight_decay": 0.,
        "optimizer": args.optimizer, "lr_scheduler": args.lr_scheduler, "warmup_ratio": args.warmup_ratio,
        "gradient_checkpointing": args.gradient_checkpointing, "max_grad_norm": args.max_grad_norm,
        "selection_metric": "full/aggregate/auroc", "seed": args.seed,
        "trainable_parameters": sum(p.numel() for p in parameters), "adapter_method": None,
        "lora_rank": None, "lora_alpha": None, "cohort": args.cohort, "task": args.task,
        "communication_hops": architecture.config["max_depth"], "resume_from": args.resume_from_checkpoint}
    save_json(root / "training_metadata.json", metadata)
    save_json(root / "training_identity.json", identity)
    wandb_run.summary.update(native_data=identity["cohorts"], sample_unit="prediction_example")
    print(json.dumps({"training_examples": len(train_loader.dataset), "validation_examples": len(val_loader.dataset),
        "maximum_epochs": args.epochs, "patience": args.early_stopping_patience,
        "checkpoint_every_updates": args.checkpoint_every_updates,
        "trainable_parameters": metadata["trainable_parameters"]}), flush=True)
    if hasattr(wandb_run, "define_metric"):
        wandb_run.define_metric("epoch")
        wandb_run.define_metric("train/*", step_metric="epoch")
        wandb_run.define_metric("val/*", step_metric="epoch")
    gradients_checked = False
    train_metrics_buffer, val_metrics_buffer = None, None
    train_ce_sum, val_ce_sum, train_batch, val_batch = 0., 0., 0, 0

    def checkpoint(epoch, phase, best=False):
        progress = {"epoch": epoch, "phase": phase, "train_batch": train_batch, "val_batch": val_batch,
            "train_ce_sum": train_ce_sum, "val_ce_sum": val_ce_sum,
            "train_metrics": train_metrics_buffer.state_dict() if phase != "epoch_complete" else None,
            "val_metrics": val_metrics_buffer.state_dict() if phase == "val" else None}
        value = {"protocol": "latent_information_flow_v1", "blocks": architecture.blocks.state_dict(),
            "card": architecture.system_card, "card_signature": identity["card_signature"],
            "backbone": identity["backbone"], "identity": identity,
            "metadata": {**metadata, "checkpoint_epoch": epoch, "best_epoch": best_epoch},
            "epoch": epoch, "best_auc": best_auc, "best_epoch": best_epoch, "stale_epochs": stale,
            "patience_best_auc": patience_auc, "optimizer_updates": update,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "native_progress": progress,
            "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
        for filename in (["last.pt", "best.pt"] if best else ["last.pt"]):
            temporary = root / f".{filename}.{uuid4().hex}.tmp"
            torch.save(value, temporary)
            os.replace(temporary, root / filename)
        save_json(root / "last_checkpoint.json", {"checkpoint": str((root / "last.pt").resolve()),
            "epoch": epoch, "phase": phase, "optimizer_updates": update,
            "completed_train_examples": len(train_metrics_buffer), "completed_val_examples": len(val_metrics_buffer)})

    if args.early_stopping_patience and stale >= args.early_stopping_patience:
        start_epoch = args.epochs + 1
    last_epoch = saved["epoch"] if saved else 0
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics_buffer = PredictionBuffer(len(train_loader.dataset), args.task, predictors)
        val_metrics_buffer = PredictionBuffer(len(val_loader.dataset), args.task, predictors)
        train_ce_sum, val_ce_sum, train_batch, val_batch = 0., 0., 0, 0
        phase = "train"
        if resume and resume["epoch"] == epoch and resume["phase"] != "epoch_complete":
            phase = resume["phase"]
            train_metrics_buffer.load_state_dict(resume["train_metrics"])
            if resume["val_metrics"] is not None:
                val_metrics_buffer.load_state_dict(resume["val_metrics"])
            train_ce_sum, val_ce_sum = resume["train_ce_sum"], resume["val_ce_sum"]
            train_batch, val_batch = resume["train_batch"], resume["val_batch"]
        if phase == "train":
            architecture.train()
            architecture.set_trace_phase(f"training/epoch_{epoch:02d}")
            train_loader.sampler.set_epoch(epoch, len(train_metrics_buffer))
            optimizer.zero_grad(set_to_none=True)
            group_stays = 0
            with (architecture.trace_dir / "traces.jsonl").open("a") as traces:
                progress = tqdm(train_loader, total=batches, initial=train_batch,
                                desc=f"Train epoch {epoch}/{args.epochs}", unit="batch")
                for batch_number, batch in enumerate(progress, train_batch + 1):
                    output = architecture.forward_batch(batch)
                    loss = F.nll_loss(output["log_probabilities"], _targets(args, batch, architecture.bridge.device))
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite native training CE.")
                    (loss * len(batch)).backward()
                    group_stays += len(batch)
                    train_ce_sum += float(loss.detach()) * len(batch)
                    rows = _attach_labels(output["results"], batch)
                    train_metrics_buffer.extend(rows)
                    if args.native_trace_every == 0 or batch_number % args.native_trace_every == 0:
                        for row in rows:
                            traces.write(json.dumps(row, allow_nan=False) + "\n")
                        traces.flush()
                    train_batch = batch_number
                    if batch_number % args.gradient_accumulation_steps == 0 or batch_number == batches:
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad.div_(group_stays)
                        norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
                        if not gradients_checked:
                            mapping = {key: (None if value.grad is None else float(value.grad.norm()))
                                       for key, value in architecture.blocks.named_parameters()}
                            if not any(value is not None and value > 0 for value in mapping.values()):
                                raise RuntimeError("No gradient reached the learned modules.")
                            if any(p.grad is not None for p in architecture.model.parameters()):
                                raise RuntimeError("Frozen Qwen accumulated weight gradients.")
                            save_json(root / "first_batch_gradients.json", mapping)
                            gradients_checked = True
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        group_stays = 0
                        update += 1
                        wandb_run.log({"optimizer/updates": update, "optimizer/lr": scheduler.get_last_lr()[0],
                            "optimizer/gradient_norm": float(norm), "epoch": epoch})
                        if update % args.checkpoint_every_updates == 0:
                            checkpoint(epoch, "train")
                    wandb_run.log({"epoch": epoch, "train_batch/cross_entropy": float(loss.detach()),
                                   "train_batch/examples_seen": len(train_metrics_buffer), "optimizer/updates": update})
                    progress.set_postfix(ce=f"{float(loss.detach()):.4f}", updates=update)
                    del output, loss
            checkpoint(epoch, "val")
        architecture.eval()
        architecture.set_trace_phase(f"validation/epoch_{epoch:02d}")
        val_loader.sampler.set_epoch(epoch, len(val_metrics_buffer))
        val_batches = math.ceil(len(val_loader.dataset) / args.inference_batch_size)
        with torch.no_grad(), (architecture.trace_dir / "predictions.jsonl").open("a") as predictions:
            progress = tqdm(val_loader, total=val_batches, initial=val_batch, desc=f"Validate epoch {epoch}", unit="batch")
            for batch_number, batch in enumerate(progress, val_batch + 1):
                output = architecture.forward_batch(batch)
                val_ce_sum += float(F.nll_loss(output["log_probabilities"], _targets(args, batch, architecture.bridge.device), reduction="sum"))
                rows = _attach_labels(output["results"], batch)
                val_metrics_buffer.extend(rows)
                if args.native_trace_every == 0 or batch_number % args.native_trace_every == 0:
                    for row in rows:
                        predictions.write(json.dumps(row, allow_nan=False) + "\n")
                    predictions.flush()
                val_batch = batch_number
                if batch_number % args.checkpoint_every_updates == 0:
                    checkpoint(epoch, "val")
        _, labels, _, probabilities, _ = val_metrics_buffer.arrays()
        auc = float(roc_auc_score(labels, probabilities))
        train_metrics = _epoch_metrics(train_metrics_buffer, args.task, args.ece_bins)
        val_metrics = _epoch_metrics(val_metrics_buffer, args.task, args.ece_bins)
        improved = auc > best_auc
        if improved:
            best_auc, best_epoch = auc, epoch
        if auc > patience_auc + args.early_stopping_min_delta:
            patience_auc, stale = auc, 0
        else:
            stale += 1
        record = {"epoch": epoch, "optimizer_updates": update, "train_cross_entropy": train_ce_sum / len(train_metrics_buffer),
            "validation_cross_entropy": val_ce_sum / len(val_metrics_buffer), "validation_auroc": auc,
            "best_validation_auroc": best_auc, "best_epoch": best_epoch, "epochs_without_improvement": stale,
            "train_examples": len(train_metrics_buffer), "validation_examples": len(val_metrics_buffer),
            "train_metrics": train_metrics, "validation_metrics": val_metrics}
        with (root / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        save_json(architecture.trace_dir / "epoch_metrics.json", record)
        checkpoint(epoch, "epoch_complete", best=improved)
        save_json(root / "best_checkpoint.json", {"checkpoint": str((root / "best.pt").resolve()),
            "epoch": best_epoch, "validation_auroc": best_auc, "learning_rate": args.learning_rate})
        wandb_run.log({"epoch": epoch, "train/cross_entropy": record["train_cross_entropy"],
            "val/cross_entropy": record["validation_cross_entropy"], "val/best_auroc": best_auc,
            "val/stale_epochs": stale, **{f"train/{key}": value for key, value in train_metrics.items() if value is not None},
            **{f"val/{key}": value for key, value in val_metrics.items() if value is not None}})
        print(json.dumps({key: value for key, value in record.items() if key not in {"train_metrics", "validation_metrics"}}), flush=True)
        last_epoch, resume = epoch, None
        if args.early_stopping_patience and stale >= args.early_stopping_patience:
            break
    summary = {"status": "completed", "last_epoch": last_epoch, "best_epoch": best_epoch,
        "best_validation_auroc": best_auc, "learning_rate": args.learning_rate,
        "checkpoint": str((root / "best.pt").resolve()), "identity": identity, "training_metadata": metadata}
    save_json(root / "training_summary.json", summary)
    wandb_run.summary.update(best_validation_auroc=best_auc, best_epoch=best_epoch,
                             best_checkpoint=str((root / "best.pt").resolve()), optimizer_updates=update)
    return summary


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
        identity = value["identity"]
        identities.append(identity)
        checkpoint = checkpoint_path(value["checkpoint"])
        candidates.append({"checkpoint": str(checkpoint), "validation_auroc": score,
            "learning_rate": value["learning_rate"], "best_epoch": value["best_epoch"],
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select a latent checkpoint using validation only.")
    parser.add_argument("command", choices=["select"])
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-trials", type=int, default=5)
    options = parser.parse_args()
    select_best(options.runs_root, options.output, options.expected_trials)