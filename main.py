import json
import math
import os
import random
import sys
import time
from uuid import uuid4

import numpy as np
import torch
import wandb
from tqdm import tqdm

from arguments import args_parser, validate_args
from backbones import load_backbone, is_oom_error
from data.data_utils import load_training_data, load_inference_data
from agent_architectures import resolve_system_card, build_architecture
from evaluation import evaluate_predictions


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            indent=2,
            allow_nan=False,
        )


def get_training_metadata(args):
    """Identify how the agent weights were trained."""

    if args.mode == "train":
        metadata = dict(vars(args))
        if getattr(args, "resolved_system_card", {}).get("execution_mode") == "latent_baseline":
            metadata.update(training_method=args.resolved_system_card["method"], train_target=args.baseline_phase,
                            adapter_method=None, lora_rank=None, lora_alpha=None)
        if getattr(args, "resolved_system_card", {}).get("execution_mode") == "communication_vectors":
            metadata.update(train_target=("communication_vectors" if args.resolved_system_card["execution_mode"] == "communication_vectors" else "information_blocks"), adapter_method=None,
                            lora_rank=None, lora_alpha=None)
        return metadata

    if getattr(args, "latent_checkpoint", None):
        from training import load_training_metadata
        return load_training_metadata(args)

    if getattr(args, "agent_checkpoints", None):
        from training import load_training_metadata

        metadata = load_training_metadata(args)

        if not metadata.get("training_method"):
            raise ValueError(
                "Checkpoint metadata must identify the training method."
            )

        return metadata

    if args.training_method != "none":
        raise ValueError(
            "Agent training provenance requires --agent_checkpoints. "
            "Use --training_method none for frozen agents."
        )

    return {
        "training_method": "none",
        "num_train_samples": 0,
    }


def build_run_name(args):
    metadata = args.training_metadata
    method = metadata["training_method"]

    parts = [
        args.mode,
        args.dataset + (f"_{args.cohort}" if args.dataset == "critical_mm" else ""),
        args.task,
        args.system_name,
        args.model_id.rstrip("/").rsplit("/", 1)[-1],
        f"training={method}",
    ]

    if method != "none":
        for label, key in [
            ("ntrain", "num_train_samples"),
            ("lr", "learning_rate"),
            ("epochs", "epochs"),
            ("adapter", "adapter_method"),
            ("rank", "lora_rank"),
            ("alpha", "lora_alpha"),
        ]:
            value = metadata.get(key)

            if value is not None:
                parts.append(f"{label}={value}")

    if args.mode == "inference":
        count = {
            "train": args.num_train_samples,
            "val": args.num_val_samples,
            "test": args.num_test_samples,
        }[args.split]

        parts.extend([
            f"split={args.split}",
            f"neval={count}",
        ])

    batch_size = (
        args.batch_size
        if args.mode == "train"
        else args.inference_batch_size
    )

    parts.extend([
        f"bs={batch_size}",
        f"seed={args.seed}",
    ])

    name = "__".join(str(part) for part in parts)
    name = name.replace("/", "_").replace("\\", "_").replace(" ", "_")

    # Keep directory names within filesystem limits.
    # Complete settings remain available in run_config.json.
    prefix = name.encode("utf-8")[:220].decode(
        "utf-8",
        errors="ignore",
    )

    return f"{prefix}__{uuid4().hex[:8]}"


def load_architecture(args):
    large_offload_models = {"Qwen/Qwen3.5-27B", "google/medgemma-2-26B-A4B-it"}
    if args.resolved_system_card.get("execution_mode") == "latent_baseline":
        args.native_frozen_cpu_offload = (
            args.resolved_system_card["method"] == "latcom"
            and args.mode == "train"
            and args.model_id in large_offload_models
        )
    if args.resolved_system_card.get("execution_mode") == "latent_baseline" and args.resolved_system_card["method"] == "interlat":
        if args.mode == "inference":
            from tools import checkpoint_info
            args.native_weights_path = checkpoint_info(args.latent_checkpoint)["model_path"]
            args.native_processor_from_weights = True
        elif args.mode == "train" and getattr(args, "resume_from_checkpoint", None):
            from tools import checkpoint_info
            args.native_weights_path = checkpoint_info(os.path.join(args.resume_from_checkpoint, "last"))["model_path"]
            args.native_processor_from_weights = True
    model, processor = load_backbone(args)

    return build_architecture(
        args,
        model=model,
        processor=processor,
        system_card=args.resolved_system_card,
    )


def training_pipeline(args, wandb_run):
    """Train agents for supervised comparison experiments."""

    from training import train_vectors

    train_loader, val_loader = load_training_data(args)
    if args.resolved_system_card["execution_mode"] == "latent_baseline":
        if args.baseline_phase == "prepare":
            from training import prepare_targets
            model, processor = load_backbone(args)
            return prepare_targets(args, model, processor, train_loader)
        from training import train_baseline
        architecture = load_architecture(args)
        return train_baseline(args, architecture, train_loader, val_loader, wandb_run)
    architecture = load_architecture(args)

    trainer = train_vectors
    return trainer(
        args=args,
        architecture=architecture,
        train_loader=train_loader,
        val_loader=val_loader,
        wandb_run=wandb_run,
    )


def inference_pipeline(args, wandb_run):
    """Evaluate one system card on validation or test stays."""

    loader = load_inference_data(args)
    architecture = load_architecture(args)
    architecture.eval()

    native = args.dataset == "critical_mm"
    if native:
        from evaluation import PredictionBuffer
        predictors = [a["id"] for a in architecture.system_card["agents"] if "predict" in a["tools"]]
        results = PredictionBuffer(len(loader.dataset), args.task, predictors,
            aggregation=architecture.system_card.get("aggregation", "mean"))
        wandb_run.summary["native_data"] = loader.dataset.provenance
    else:
        results = []
    seen_stays = set()
    usage_totals, active_seconds = {}, 0.0

    resumed_map = {}
    resume_path = getattr(args, "resume_predictions", None)
    if resume_path:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume predictions file not found: {resume_path}")
        skipped_lines = 0
        with open(resume_path, "r", encoding="utf-8") as rhandle:
            for line in rhandle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped_lines += 1
                    continue
                if (
                    not isinstance(record, dict)
                    or not record.get("prediction_available", True)
                    or not isinstance(record.get("traces"), list)
                    or not record["traces"]
                ):
                    skipped_lines += 1
                    continue
                key = str(record["sample_id"]) if native else str(record.get("stay_id", ""))
                if not key or key in resumed_map:
                    continue
                resumed_map[key] = record
        print(
            f"[resume] Loaded {len(resumed_map)} completed predictions from {resume_path}"
            + (f" (ignored {skipped_lines} truncated/incomplete lines)" if skipped_lines else ""),
            flush=True,
        )

    predictions_path = os.path.join(
        args.output_dir,
        "predictions.jsonl",
    )

    started = time.perf_counter()
    resumed_used = 0

    with open(predictions_path, "w", encoding="utf-8") as handle:
        with torch.inference_mode():
            for batch_index, batch in enumerate(
                tqdm(
                    loader,
                    desc=f"Inference: {args.system_name}",
                    unit="batch",
                ),
                start=1,
            ):
                to_run = []
                batch_resumed = []
                for patient in batch:
                    stay_id = str(patient["stay_id"])
                    key = str(patient.get("sample_id", stay_id)) if native else stay_id
                    if key in resumed_map:
                        cached = resumed_map[key]
                        if cached.get("ground_truth") == dict(patient["labels"]):
                            batch_resumed.append((patient, cached))
                            continue
                    to_run.append(patient)

                batch_results = []
                if to_run:
                    # Outcome labels are reserved for evaluation.
                    inputs = [
                        {
                            key: value
                            for key, value in patient.items()
                            if key not in {
                                "labels",
                                "ground_truth",
                                "label",
                            }
                        }
                        for patient in to_run
                    ]

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    active_started = time.perf_counter()
                    batch_results = architecture.predict_batch(inputs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    active_seconds += time.perf_counter() - active_started
                    if hasattr(architecture, "last_batch_usage"):
                        for key, value in architecture.last_batch_usage.items():
                            usage_totals[key] = usage_totals.get(key, 0) + value

                    if len(batch_results) != len(to_run):
                        raise RuntimeError(
                            "Prediction count does not match batch size."
                        )

                resumed_lookup = {
                    (str(p.get("sample_id", p["stay_id"])) if native else str(p["stay_id"])): cached
                    for p, cached in batch_resumed
                }
                fresh_iter = iter(batch_results)

                for patient in batch:
                    stay_id = str(patient["stay_id"])
                    sample_id = str(patient.get("sample_id", stay_id))
                    key = sample_id if native else stay_id

                    if key in resumed_lookup:
                        result = resumed_lookup[key]
                        resumed_used += 1
                    else:
                        prediction = next(fresh_iter)
                        if str(prediction["stay_id"]) != stay_id:
                            raise RuntimeError(
                                "Predictions do not match the input stay order."
                            )
                        if native and prediction.get("sample_id") != sample_id:
                            raise RuntimeError("Predictions do not match native stay/hour sample IDs.")
                        if (
                            not isinstance(prediction.get("traces"), list)
                            or not prediction["traces"]
                        ):
                            raise RuntimeError(
                                f"Missing execution trace for stay {stay_id}."
                            )
                        result = dict(prediction)
                        if not prediction.get("prediction_available", True):
                            raise RuntimeError(f"Incomplete prediction for {sample_id}; the run stops without aggregate metrics.")
                        result["ground_truth"] = dict(patient["labels"])
                        result["available_modalities"] = (
                            patient["available_modalities"]
                        )
                        result["complete_case"] = bool(
                            patient["complete_case"]
                        )
                        result["ehr_truncated"] = bool(
                            patient.get("ehr_truncated", False)
                        )

                    if not native and stay_id in seen_stays:
                        raise RuntimeError(
                            f"Duplicate prediction for stay {stay_id}."
                        )

                    handle.write(
                        json.dumps(result, allow_nan=False) + "\n"
                    )

                    results.append(result)
                    if not native:
                        seen_stays.add(stay_id)

                # Preserve completed batches if a later batch fails.
                if to_run or batch_index % 100 == 0:
                    handle.flush()

                if to_run or batch_index % 100 == 0:
                    wandb_run.log({
                        ("inference/completed_examples" if native else "inference/completed_stays"): len(results),
                        "inference/completed_batches": batch_index,
                    })
        handle.flush()
    if resumed_used:
        print(f"[resume] Reused {resumed_used}/{len(results)} predictions; computed {len(results) - resumed_used} newly.", flush=True)

    if not results:
        raise RuntimeError("Inference produced no results.")
    if len(results) != len(loader.dataset):
        raise RuntimeError("Inference did not cover every selected example.")

    wandb_run.summary["prediction_seconds"] = (
        time.perf_counter() - started
    )
    wandb_run.summary["evaluated_examples" if native else "evaluated_stays"] = len(results)

    metrics = evaluate_predictions(
        results,
        args.output_dir,
        args.system_name,
        task=args.task,
        ece_bins=args.ece_bins,
        bootstraps=args.bootstraps,
        seed=args.seed,
    )
    blocks = getattr(architecture, "blocks", None)
    metrics["trainable_parameters"] = sum(p.numel() for p in blocks.parameters() if p.requires_grad) if blocks is not None else 0
    if hasattr(architecture, "learned_parameter_count"):
        metrics["trainable_parameters"] = architecture.learned_parameter_count
    if usage_totals:
        metrics["usage"] = usage_totals
    metrics["active_inference_seconds"] = active_seconds

    save_json(
        os.path.join(args.output_dir, "metrics.json"),
        metrics,
    )

    wandb_run.log(metrics)

    print(f"Predictions: {predictions_path}", flush=True)

    return metrics


def main():
    parser = args_parser()
    args = validate_args(parser.parse_args())

    if args.mode not in {"train", "inference"}:
        raise ValueError(f"Unknown mode: {args.mode}")

    if args.mode == "inference" and args.split not in {
        "train", "val", "test"
    }:
        raise ValueError(
            "Inference requires --split train, val, or test."
        )

    set_seed(args.seed)

    # Resolve a supplied card or one of the four architecture presets.
    args.resolved_system_card = resolve_system_card(args)
    args.system_name = args.resolved_system_card["name"]
    if args.resolved_system_card["execution_mode"] == "latent_baseline":
        method = args.resolved_system_card["method"]
        phases = {"interlat": {"interlat"}, "latcom": {"latcom_stage1", "latcom_stage2"},
                  "recursivemas": {"recursive_inner", "recursive_outer"}, "latentmas": set()}
        if args.mode == "train":
            if args.training_method != "baselines" or args.baseline_phase not in phases[method] | {"prepare"}:
                raise ValueError("Select an explicit training phase for this baseline with --training_method baselines.")
            if args.baseline_phase == "prepare":
                if args.seed != 42 or args.baseline_initial or args.latent_checkpoint:
                    raise ValueError("Shared target preparation uses teacher seed 42 and the original frozen backbone.")
            else:
                needs_initial = args.baseline_phase in {"latcom_stage2", "recursive_outer"}
                if bool(args.baseline_initial) != needs_initial:
                    raise ValueError("Only the second training stage loads --baseline_initial from its completed predecessor.")
                settings = args.resolved_system_card["training"][args.baseline_phase]
                args.batch_size = settings["batch_size"]
                args.learning_rate = settings["learning_rate"]
                args.epochs = settings["epochs"]
                args.gradient_accumulation_steps = settings["gradient_accumulation_steps"]
                args.gradient_checkpointing = True
        elif args.training_method != "none" or args.baseline_phase or (bool(args.latent_checkpoint) != (method != "latentmas")):
            raise ValueError("Inference uses --training_method none and a final trained checkpoint, except training free LatentMAS.")
    if args.resolved_system_card["execution_mode"] == "communication_vectors":
        # Explicit CLI options override card training defaults.
        option_dest = {flag: action.dest for action in parser._actions for flag in action.option_strings}
        explicit = {option_dest[token.split("=", 1)[0]] for token in sys.argv[1:]
                    if token.split("=", 1)[0] in option_dest}
        actions = {action.dest: action for action in parser._actions}
        if args.mode == "train":
            for name, value in args.resolved_system_card.get("training", {}).items():
                if name in explicit:
                    continue
                action = actions[name]
                if isinstance(action, __import__("argparse").BooleanOptionalAction):
                    if not isinstance(value, bool):
                        raise ValueError(f"Card training.{name} must be boolean.")
                elif action.type:
                    value = action.type(value)
                setattr(args, name, value)
            validate_args(args)
            expected = "vectors"
            if args.training_method != expected:
                raise ValueError(f"Use --training_method {expected} for this architecture.")
        elif not args.latent_checkpoint:
            raise ValueError("Latent inference requires --latent_checkpoint.")

    if args.resolved_system_card["execution_mode"] == "communication_vectors":
        if args.batch_size != 3 or args.inference_batch_size != 3:
            raise ValueError("Communication-vector runs retain patient batch size 3.")
        if args.mode == "train":
            from training import load_rates
            if not args.learning_rate_manifest:
                raise ValueError("Training requires one shared --learning_rate_manifest.")
            rates = load_rates(args.learning_rate_manifest)
            if getattr(args, "learning_rate_selection", None):
                selection_path = os.path.abspath(args.learning_rate_selection)
                with open(selection_path, "r", encoding="utf-8") as handle:
                    selection = json.load(handle)
                idx = selection.get("learning_rate_index")
                if idx is None:
                    lr_val = selection.get("learning_rate")
                    matches = [i for i, r in enumerate(rates) if math.isclose(r, lr_val, rel_tol=1e-9, abs_tol=0.0)]
                    if len(matches) != 1:
                        raise ValueError(f"Could not match selected learning rate {lr_val} in manifest.")
                    idx = matches[0]
                if args.learning_rate_index is not None and args.learning_rate_index != idx:
                    raise ValueError("--learning_rate_index conflicts with --learning_rate_selection.")
                args.learning_rate_index = int(idx)
            if args.learning_rate_index not in range(len(rates)):
                raise ValueError("Training requires --learning_rate_index 0..4 or --learning_rate_selection.")
            selected_rate = rates[args.learning_rate_index]
            if "learning_rate" in explicit and args.learning_rate != selected_rate:
                raise ValueError("Explicit --learning_rate conflicts with the selected shared manifest entry.")
            args.learning_rate = selected_rate

    args.training_metadata = get_training_metadata(args)
    args.run_name = build_run_name(args)

    args.output_dir = os.path.abspath(
        os.path.join(args.output_dir, args.run_name)
    )

    os.makedirs(args.output_dir, exist_ok=False)
    
    args.trace_events_path = os.path.join(
        args.output_dir,
        "trace_events.jsonl",
    )
    
    args.model_calls_path = os.path.join(
        args.output_dir,
        "model_calls.jsonl",
    )

    save_json(
        os.path.join(args.output_dir, "run_config.json"),
        vars(args),
    )
    save_json(
        os.path.join(args.output_dir, "system_card.json"),
        args.resolved_system_card,
    )

    print(f"Run: {args.run_name}", flush=True)
    print(f"System: {args.system_name}", flush=True)
    print(f"Output: {args.output_dir}", flush=True)
    if args.dataset == "critical_mm":
        print("Native cohort provenance is recorded in the experiment metadata.", flush=True)
    else:
        print(f"Cohort manifests: {os.path.join(args.output_dir, 'cohorts')}", flush=True)

    with wandb.init(
        project=os.getenv(
            "WANDB_PROJECT",
            "AgentiController",
        ),
        name=args.run_name,
        config=vars(args),
        dir=args.output_dir,
    ) as wandb_run:
        wandb_run.summary["status"] = "running"

        try:
            if args.mode == "train":
                training_pipeline(args, wandb_run)
            else:
                inference_pipeline(args, wandb_run)

        except Exception as error:
            failure = {
                "status": "failed",
                "kind": (
                    "out_of_memory"
                    if is_oom_error(error)
                    else "error"
                ),
                "error_type": type(error).__name__,
                "message": str(error),
                "system_name": args.system_name,
                "model_id": args.model_id,
                "mode": args.mode,
                "split": (
                    args.split
                    if args.mode == "inference"
                    else None
                ),
                "call_context": getattr(error, "call_context", None),
                "trace_events_path": args.trace_events_path,
                "model_calls_path": args.model_calls_path,
            }

            print(
                f"FATAL: {failure['kind']}: {error}",
                file=sys.stderr,
                flush=True,
            )

            try:
                save_json(
                    os.path.join(args.output_dir, "failure.json"),
                    failure,
                )
            except Exception as logging_error:
                print(
                    f"Could not save failure: {logging_error}",
                    file=sys.stderr,
                )

            try:
                wandb_run.summary.update(failure)
            except Exception as logging_error:
                print(
                    f"Could not log failure: {logging_error}",
                    file=sys.stderr,
                )

            raise

        else:
            wandb_run.summary["status"] = "completed"


if __name__ == "__main__":
    main()
