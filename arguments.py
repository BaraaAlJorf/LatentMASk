"""Arguments shared by candidate evaluation and supervised training."""

import argparse
import math
from pathlib import Path


def positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("Use a positive integer.") from error
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def nonnegative_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("Use zero or a positive integer.") from error
    if number < 0:
        raise argparse.ArgumentTypeError("Use zero or a positive integer.")
    return number


def positive_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("Use a positive finite number.") from error
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Use a positive finite number.")
    return number


def sample_count(value):
    return "all" if str(value).lower() == "all" else positive_int(value)


def hours_or_all(value):
    return None if str(value).lower() == "all" else positive_float(value)


def args_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate system cards or train clinical agent models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    pipeline = parser.add_argument_group("Pipeline and system")
    pipeline.add_argument("--mode", required=True)
    pipeline.add_argument("--system_card", required=True,
                          help="System card JSON path, including baseline configurations.")
    pipeline.add_argument("--dataset", default="mimic")
    pipeline.add_argument("--task", default="mortality")
    pipeline.add_argument("--seed", type=int, default=42)
    pipeline.add_argument("--max_query_edges", type=positive_int, default=3)
    pipeline.add_argument("--max_invalid_attempts", type=positive_int, default=3)
    pipeline.add_argument("--output_dir", default=str(Path(__file__).resolve().parent / "results"))

    data = parser.add_argument_group("Data and stay sampling")
    data.add_argument("--data_dir", default=None,
                      help="Directory containing train.jsonl, val.jsonl and test.jsonl.")
    data.add_argument("--los_label_provenance", default="builtin",
                      help="builtin uses the confirmed ICU LOS definition embedded in data_utils; a custom JSON path is also supported.")
    for split in ("train", "val", "test"):
        data.add_argument(f"--{split}_data_path", default=None)
        data.add_argument(f"--num_{split}_samples", type=sample_count, default="all",
                          help="Number of distinct stays, or 'all'.")
    data.add_argument("--split", default="test",
                      help="Split to execute in inference mode, including train for evolution.")
    data.add_argument("--modalities", nargs="+", default=["ehr", "cxr", "rr", "ps"])
    data.add_argument("--train_complete_cases_only",
                      action=argparse.BooleanOptionalAction, default=False,
                      help="Filter training stays to those with every requested modality.")
    data.add_argument("--num_workers", type=nonnegative_int, default=4)
    native = parser.add_argument_group("Native EHR and diagnosis data")
    native.add_argument("--cohort", default=None)
    native.add_argument("--critical_mm_repo", default="/scratch/baj321/critical-mm")
    native.add_argument("--cv_rep", type=nonnegative_int, default=0)
    native.add_argument("--fold", type=nonnegative_int, default=0)
    native.add_argument("--hourly_history_hours", type=nonnegative_int, default=25)
    native.add_argument("--stay_level_landmark", type=positive_int, default=None,
        help="Optional stay-level landmark hour (e.g. 24) for aki/sepsis: uses hours 0..H to predict any post-H onset.")
    native.add_argument("--native_ram_cache_mb", type=positive_int, default=128)
    native.add_argument("--diagnosis_names_csv", default="builtin",
        help="builtin uses the supplied diagnosis mapping embedded in data_utils; a custom CSV path is also supported.")
    native.add_argument("--checkpoint_every_updates", type=positive_int, default=100)
    native.add_argument("--native_trace_every", type=nonnegative_int, default=0,
        help="0 saves all native training traces; N saves every Nth batch plus all metrics. Test traces are always saved.")

    ehr = parser.add_argument_group("Shared EHR processing")
    ehr.add_argument("--ehr_serialization", default="log")
    ehr.add_argument("--ehr_max_hours", type=hours_or_all, default=None,
                     metavar="HOURS_OR_ALL",
                     help="Shared observation window; all keeps all supplied nonnegative hours.")
    ehr.add_argument("--ehr_max_lines", type=positive_int, default=None,
                     help="Optional log line cap including its header; skip marker is extra. "
                          "500 reproduces the original first 100 plus last 400 lines.")

    backbone = parser.add_argument_group("Backbone")
    backbone.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    backbone.add_argument("--processor_id", default=None)
    backbone.add_argument("--model_revision", default=None)
    backbone.add_argument("--hf_cache", default=None,
        help="Existing Hugging Face cache. New backbones load cached files only.")
    backbone.add_argument("--dtype", default="auto")
    backbone.add_argument("--device_map", default="auto")
    backbone.add_argument("--max_memory_per_gpu", default=None,
                          help="Explicit weight placement budget such as 40GiB; no automatic OOM adjustment.")
    backbone.add_argument("--trust_remote_code",
                          action=argparse.BooleanOptionalAction, default=True)

    training = parser.add_argument_group("Model weight training")
    training.add_argument("--training_method", default="none", choices=["none", "vectors", "baselines"],
                          help="none for inference, vectors for the proposal, baselines for baseline training phases.")
    training.add_argument("--train_target", default="agents")
    training.add_argument("--learning_rate", type=positive_float, default=1e-4)
    training.add_argument("--learning_rate_manifest", default=None,
        help="One frozen five-rate manifest shared across every new proposal and ablation.")
    training.add_argument("--learning_rate_index", type=nonnegative_int, default=None,
        help="Zero based index 0 through 4 in the shared manifest.")
    training.add_argument("--learning_rate_selection", default=None,
        help="Optional completed selection.json (e.g. from seed 42) supplying the winning learning rate for replicate seeds.")
    training.add_argument("--batch_size", type=positive_int, default=3)
    training.add_argument("--inference_batch_size", type=positive_int, default=3)
    training.add_argument("--gradient_accumulation_steps", type=positive_int, default=1)
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--optimizer", default="adamw")
    training.add_argument("--weight_decay", type=float, default=0.0)
    training.add_argument("--lr_scheduler", default="linear")
    training.add_argument("--warmup_ratio", type=float, default=0.03)
    training.add_argument("--max_grad_norm", type=positive_float, default=1.0)
    training.add_argument("--gradient_checkpointing",
                          action=argparse.BooleanOptionalAction, default=False)
    training.add_argument("--early_stopping_patience", type=nonnegative_int, default=3)
    training.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    training.add_argument("--selection_metric", default="auroc")

    adapters = parser.add_argument_group("LoRA and QLoRA")
    adapters.add_argument("--adapter_method", default="lora")
    adapters.add_argument("--lora_rank", type=positive_int, default=16)
    adapters.add_argument("--lora_alpha", type=positive_int, default=32)
    adapters.add_argument("--lora_dropout", type=float, default=0.05)
    adapters.add_argument("--lora_target_modules", nargs="+",
                          default=["q_proj", "k_proj", "v_proj", "o_proj"])
    adapters.add_argument("--lora_bias", default="none")
    adapters.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction,
                          default=None, help="Defaults to enabled for qlora, disabled otherwise.")
    adapters.add_argument("--quantization_type", default="nf4")
    adapters.add_argument("--double_quant", action=argparse.BooleanOptionalAction, default=True)

    checkpoints = parser.add_argument_group("Checkpoints")
    checkpoints.add_argument("--checkpoint_dir", default=None)
    checkpoints.add_argument("--agent_checkpoints", default=None,
                             help="JSON manifest mapping agent IDs to checkpoints.")
    checkpoints.add_argument("--resume_from_checkpoint", default=None)
    checkpoints.add_argument("--resume_predictions", default=None,
                             help="Partial predictions.jsonl from an interrupted inference run to resume from.")
    checkpoints.add_argument("--latent_checkpoint", default=None,
                             help="Latent best.pt, run directory, or selection.json.")
    latent = parser.add_argument_group("Vector execution")
    latent.add_argument("--latent_cache_dir", default=None,
                        help="Shared frozen evidence cache; reuse it across learning rates.")
    latent.add_argument("--prepare_latent_cache", action="store_true",
                        help="Prepare train and validation features without optimizer updates.")
    latent.add_argument("--query_initialization", choices=["distinct_token_embeddings", "gaussian_0.02"], default=None,
                        help="Explicit unresolved choice for the new method; no default is selected.")
    latent.add_argument("--query_initialization_seed", type=int, default=None,
                        help="Defaults to the run seed when a new vector card leaves this unspecified.")
    latent.add_argument("--baseline_phase", choices=["prepare", "interlat", "recursive_inner", "recursive_outer", "latcom_stage1", "latcom_stage2"], default=None)
    latent.add_argument("--baseline_targets", default=None, help="Completed shared training target preparation directory.")
    latent.add_argument("--baseline_initial", default=None, help="Completed preceding baseline training phase.")

    generation = parser.add_argument_group("Generation defaults")
    generation.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=False)
    generation.add_argument("--temperature", type=positive_float, default=1.0)
    generation.add_argument("--agent_temperatures", nargs="+", type=positive_float, default=None)
    generation.add_argument("--top_p", type=float, default=1.0)
    generation.add_argument("--top_k", type=nonnegative_int, default=50)
    generation.add_argument("--max_new_tokens", type=positive_int, default=512,
                            help="Output cap for structured choices and assessments; input is not truncated.")
    generation.add_argument("--teacher_max_new_tokens", type=positive_int, default=None,
                            help="Optional cap for prepare teacher plans/rationales (defaults to --max_new_tokens).")
    generation.add_argument("--prepare_batch_size", type=positive_int, default=8,
                            help="Batch size for batched greedy teacher preparation.")

    evaluation = parser.add_argument_group("Evaluation")
    evaluation.add_argument("--ece_bins", type=positive_int, default=5)
    evaluation.add_argument("--bootstraps", type=nonnegative_int, default=1000)
    return parser


def validate_args(args):
    """Check shared settings before loading files or model weights."""
    if args.mode not in {"train", "inference"}:
        raise ValueError("--mode must be train or inference.")
    if args.system_card and not Path(args.system_card).expanduser().is_file():
        raise FileNotFoundError(f"System card not found: {args.system_card}")
    if args.split not in {"train", "val", "test"}:
        raise ValueError("--split must be train, val or test.")

    if args.mode == "train":
        if args.training_method == "none":
            raise ValueError("Model training requires --training_method.")
        if not args.train_target:
            raise ValueError("Model training requires --train_target.")
        if getattr(args, "resume_predictions", None):
            raise ValueError("--resume_predictions is for inference.")
        required_splits = ("train", "val")
    else:
        required_splits = (args.split,)
        if args.resume_from_checkpoint:
            raise ValueError("--resume_from_checkpoint is for model training.")

    for split in required_splits:
        if not args.data_dir and not getattr(args, f"{split}_data_path"):
            raise ValueError(f"Provide --data_dir or --{split}_data_path.")
    if not args.modalities or len(set(args.modalities)) != len(args.modalities):
        raise ValueError("--modalities must be nonempty and contain no duplicates.")
    if args.dataset == "critical_mm":
        if args.cohort not in {"eicu", "miiv", "nwicu", "omix", "sicdb", "inspire"}:
            raise ValueError("Select one of the six EHR/diagnosis cohorts with --cohort.")
        if args.task not in {"mortality24", "aki", "sepsis"}:
            raise ValueError("Native tasks are mortality24, aki and sepsis.")
        if set(args.modalities) != {"ehr", "dx"}:
            raise ValueError("These native experiments use --modalities ehr dx.")
        if args.ehr_max_hours is not None or args.ehr_max_lines is not None:
            raise ValueError("Native timing uses task bounds and hourly_history_hours; omit legacy EHR caps.")
        if getattr(args, "stay_level_landmark", None) is not None and args.task == "mortality24":
            raise ValueError("--stay_level_landmark applies to aki and sepsis, not mortality24.")
    elif getattr(args, "stay_level_landmark", None) is not None:
        raise ValueError("--stay_level_landmark is only supported for critical_mm aki/sepsis tasks.")
    if args.ehr_max_lines is not None:
        if args.ehr_max_lines < 2:
            raise ValueError("--ehr_max_lines must be at least 2.")
        if args.ehr_serialization != "log":
            raise ValueError("--ehr_max_lines applies to log serialization.")

    for name in ("weight_decay", "early_stopping_min_delta"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and nonnegative.")
    for name in ("warmup_ratio", "lora_dropout", "top_p"):
        value = getattr(args, name)
        if not math.isfinite(value):
            raise ValueError(f"--{name} must be finite.")
    if not 0 <= args.warmup_ratio <= 1:
        raise ValueError("--warmup_ratio must be between 0 and 1.")
    if not 0 <= args.lora_dropout < 1:
        raise ValueError("--lora_dropout must be at least 0 and below 1.")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top_p must be above 0 and at most 1.")
    if not args.do_sample and (
        args.temperature != 1.0 or args.agent_temperatures is not None
        or args.top_p != 1.0 or args.top_k != 50
    ):
        raise ValueError("CLI sampling settings require --do_sample.")

    if args.load_in_4bit is None:
        args.load_in_4bit = args.adapter_method == "qlora"
    if args.mode == "train" and args.adapter_method == "qlora" and not args.load_in_4bit:
        raise ValueError("QLoRA requires --load_in_4bit.")
    return args
