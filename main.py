import json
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
from data_utils import load_training_data, load_inference_data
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
        if getattr(args, "resolved_system_card", {}).get("execution_mode") == "latent":
            metadata.update(train_target="information_blocks", adapter_method=None,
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
    model, processor = load_backbone(args)

    return build_architecture(
        args,
        model=model,
        processor=processor,
        system_card=args.resolved_system_card,
    )


def training_pipeline(args, wandb_run):
    """Train agents for supervised comparison experiments."""

    from training import train

    train_loader, val_loader = load_training_data(args)
    architecture = load_architecture(args)

    return train(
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
        results = PredictionBuffer(len(loader.dataset), args.task, predictors)
        wandb_run.summary["native_data"] = loader.dataset.provenance
    else:
        results = []
    seen_stays = set()

    predictions_path = os.path.join(
        args.output_dir,
        "predictions.jsonl",
    )

    started = time.perf_counter()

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
                    for patient in batch
                ]

                batch_results = architecture.predict_batch(inputs)

                if len(batch_results) != len(batch):
                    raise RuntimeError(
                        "Prediction count does not match batch size."
                    )

                for patient, prediction in zip(batch, batch_results):
                    stay_id = str(patient["stay_id"])

                    if str(prediction["stay_id"]) != stay_id:
                        raise RuntimeError(
                            "Predictions do not match the input stay order."
                        )

                    sample_id = str(patient.get("sample_id", stay_id))
                    if native and prediction.get("sample_id") != sample_id:
                        raise RuntimeError("Predictions do not match native stay/hour sample IDs.")
                    if not native and stay_id in seen_stays:
                        raise RuntimeError(
                            f"Duplicate prediction for stay {stay_id}."
                        )
                        
                    if (
                        not isinstance(prediction.get("traces"), list)
                        or not prediction["traces"]
                    ):
                        raise RuntimeError(
                            f"Missing execution trace for stay {stay_id}."
                        )

                    result = dict(prediction)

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

                    handle.write(
                        json.dumps(result, allow_nan=False) + "\n"
                    )

                    results.append(result)
                    if not native:
                        seen_stays.add(stay_id)

                # Preserve completed batches if a later batch fails.
                handle.flush()

                wandb_run.log({
                    ("inference/completed_examples" if native else "inference/completed_stays"): len(results),
                    "inference/completed_batches": batch_index,
                })

    if not results:
        raise RuntimeError("Inference produced no results.")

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
    if args.dataset == "critical_mm" and args.resolved_system_card["execution_mode"] not in {"latent", "latent_mas_paper"}:
        raise ValueError("Use the native latent cards in System_Cards/Latent_Ablations/Native.")

    if args.resolved_system_card["execution_mode"] == "latent":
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
            if args.training_method != "latent":
                raise ValueError("Use --training_method latent for vector training.")
        elif not args.latent_checkpoint:
            raise ValueError("Latent inference requires --latent_checkpoint.")

    if args.resolved_system_card["execution_mode"] == "latent_mas_paper":
        if args.mode != "inference" or args.training_method != "none" or args.latent_checkpoint or args.agent_checkpoints:
            raise ValueError("Paper LatentMAS is inference-only, without learned checkpoints: use --training_method none.")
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