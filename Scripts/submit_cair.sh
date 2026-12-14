#!/usr/bin/env bash
set -euo pipefail

# Run with bash on a login node. This script submits one job per card.
# Preview without submitting: bash submit_cair.sh --dry-run
# Edit the configuration and CARDS list below.

# Repository and environment.
REPO="/scratch/baj321/agentiController"
CONDA_ENV="/scratch/baj321/conda-envs/llama3_env"
# Alternative environment already installed on your HPC:
# CONDA_ENV="/scratch/baj321/conda-envs/rlhf"
ENV_FILE="$REPO/defaults.env"

# Slurm resources. QOS="" omits the QoS argument entirely.
ACCOUNT="ccs"
PARTITION="nvidia"
# PARTITION="condo"  # Use only if this partition permits the selected resources.
# Uncomment one QoS choice.
QOS="cair"                     # Empty omits -q entirely.
# QOS="shamout"
# QOS="cair"
CPUS=8
MEMORY="96G"                    # Host RAM, not GPU memory.
TIME_LIMIT="1-00:00:00"         # Days-hours:minutes:seconds; edit for the full test run.
EXCLUDE_NODES=""                # Example: "cn256"

# Active GPU configuration: one A100 with 80 GB.
GPU_GRES="gpu:a100:1"
GPU_CONSTRAINT="80g"

# Alternative: one A100 of either memory size.
# GPU_GRES="gpu:a100:1"
# GPU_CONSTRAINT=""

# Alternative: one H100. Check the actual GRES type reported by your cluster.
# GPU_GRES="gpu:h100:1"
# GPU_CONSTRAINT=""             # Remove the A100 80g constraint for H100.

# Inspect available GPU types and features on the login node:
# sinfo -p nvidia -N -o "%N %G %f"
#
# Each card entry uses its own GPU job.
# Keep one typed --gres request; do not add an untyped --gpus request.
EXTRA_SBATCH_ARGS=(
    # "--reservation=your_reservation"
)

# Frozen candidate evaluation on a training sample. Edit SPLIT and sample counts.
SPLIT="train"
NUM_TRAIN_SAMPLES=100
NUM_VAL_SAMPLES="all"
NUM_TEST_SAMPLES="all"
TRAIN_COMPLETE_CASES_ONLY=true
TASK="mortality"
DATASET="mimic"
DATA_DIR="/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits"
# For LOS also change TASK above:
# DATA_DIR="/scratch/baj321/MedAgent/datasets/los_multimodal_dataset_splits"

SEED=42
INFERENCE_BATCH_SIZE=3
NUM_WORKERS=4

MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE="auto"
EHR_SERIALIZATION="log"
EHR_MAX_HOURS="all"
EHR_MAX_LINES="500"            # Empty disables the EHR log cap.
MAX_QUERY_EDGES=3
MAX_INVALID_ATTEMPTS=3
MAX_NEW_TOKENS=512             # Default only; per-agent card settings override it.
ECE_BINS=5
BOOTSTRAPS=1000

RUN_ROOT="$REPO/results"
WANDB_GROUP_DEFAULT="card_evolution_test"

# One JSON path per line. Relative paths are resolved from REPO.
# Add, remove or comment out entries to choose which cards get jobs.
CARDS=(
    "$REPO/System_Cards/SAS_zeroshot.json"
    # "$REPO/System_Cards/SAS_CoT.json"
    # "$REPO/System_Cards/SAS_PS_zeroshot.json"
    # "$REPO/System_Cards/MAS_independent.json"
    # "$REPO/System_Cards/MAS_centralized_query_first.json"
    # "$REPO/System_Cards/MAS_centralized_summary_first.json"
    # "$REPO/System_Cards/MAS_decentralized.json"
    # "$REPO/System_Cards/MAS_partial_access.json"
)

# Shared defaults and credentials.
if [[ -f "$ENV_FILE" ]]; then
    set -a
    source "$ENV_FILE"
    set +a
fi

# SPLIT and sample counts come from defaults.env or the settings above.
# Keep outputs and Slurm logs inside the original repository.
RUN_ROOT="$REPO/results/$SPLIT"
LOG_DIR="$REPO/logs"
QUEUE_LABEL="${QOS:-default}"

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

# Worker mode is invoked automatically by sbatch below.
if [[ "${1:-}" == "--worker" ]]; then
    [[ "$#" -eq 3 ]] || die "Worker requires a card path and output parent."
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "Worker mode requires a Slurm allocation."
    card="$2"
    output_parent="$3"
    cd "$REPO"


    PYTHON="$CONDA_ENV/bin/python"
    [[ -x "$PYTHON" ]] || die "Python executable not found: $PYTHON"
    export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export WANDB_PROJECT="${WANDB_PROJECT:-AgentiController}"
    export WANDB_GROUP="${WANDB_GROUP:-$WANDB_GROUP_DEFAULT}"
    export WANDB_DIR="$REPO/results/wandb"
    mkdir -p "$output_parent" "$WANDB_DIR"

    printf 'Job: %s\nRepository: %s\nPython: %s\nCard: %s\nResults parent: %s\n' \
        "$SLURM_JOB_ID" "$REPO" "$PYTHON" "$card" "$output_parent"

    command_args=(
        "$REPO/main.py"
        --mode inference
        --training_method none
        --system_card "$card"
        --split "$SPLIT"
        --dataset "$DATASET"
        --task "$TASK"
        --data_dir "$DATA_DIR"
        --num_train_samples "$NUM_TRAIN_SAMPLES"
        --num_val_samples "$NUM_VAL_SAMPLES"
        --num_test_samples "$NUM_TEST_SAMPLES"
        --seed "$SEED"
        --inference_batch_size "$INFERENCE_BATCH_SIZE"
        --num_workers "$NUM_WORKERS"
        --model_id "$MODEL_ID"
        --dtype "$DTYPE"
        --ehr_serialization "$EHR_SERIALIZATION"
        --ehr_max_hours "$EHR_MAX_HOURS"
        --max_new_tokens "$MAX_NEW_TOKENS"
        --max_query_edges "$MAX_QUERY_EDGES"
        --max_invalid_attempts "$MAX_INVALID_ATTEMPTS"
        --ece_bins "$ECE_BINS"
        --bootstraps "$BOOTSTRAPS"
        --output_dir "$output_parent"
    )
    if [[ "$TRAIN_COMPLETE_CASES_ONLY" == true ]]; then
        command_args+=(--train_complete_cases_only)
    fi
    if [[ -n "$EHR_MAX_LINES" ]]; then
        command_args+=(--ehr_max_lines "$EHR_MAX_LINES")
    fi
    exec "$PYTHON" -u "${command_args[@]}"
fi

# Submission mode: lightweight filesystem checks only. No model runs here.
DRY_RUN=false
case "${1:-}" in
    "") [[ "$#" -eq 0 ]] || die "Unexpected arguments." ;;
    --dry-run)
        [[ "$#" -eq 1 ]] || die "Use --dry-run without other arguments."
        DRY_RUN=true
        ;;
    *) die "Run: bash $0 [--dry-run]" ;;
esac

[[ -z "${SLURM_JOB_ID:-}" ]] || die "Launch with bash on the login node, not sbatch."
case "$SPLIT" in train|val|test) ;; *) die "SPLIT must be train, val or test." ;; esac
case "$TRAIN_COMPLETE_CASES_ONLY" in true|false) ;; *) die "TRAIN_COMPLETE_CASES_ONLY must be true or false." ;; esac
[[ -d "$REPO" ]] || die "Repository not found: $REPO"
for file in main.py arguments.py backbones.py data_utils.py agent_architectures.py tools.py evaluation.py; do
    [[ -f "$REPO/$file" ]] || die "Required repository file missing: $REPO/$file"
done
[[ -x "$CONDA_ENV/bin/python" ]] || die "Python executable not found: $CONDA_ENV/bin/python"
[[ -f "$DATA_DIR/$SPLIT.jsonl" ]] || die "Data split not found: $DATA_DIR/$SPLIT.jsonl"
[[ "${#CARDS[@]}" -gt 0 ]] || die "Add at least one JSON path to CARDS."
if [[ "$DRY_RUN" == false ]]; then
    command -v sbatch >/dev/null || die "sbatch is not available."
fi

resolved_cards=()
for card in "${CARDS[@]}"; do
    [[ "$card" == /* ]] || card="$REPO/$card"
    [[ -f "$card" ]] || die "Card not found: $card"
    resolved_cards+=("$card")
done

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
mkdir -p "$RUN_ROOT"
launch_dir="$(mktemp -d "$RUN_ROOT/${QUEUE_LABEL}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -p "$LOG_DIR" "$launch_dir/cards" "$launch_dir/runs"
manifest="$launch_dir/jobs.tsv"
printf 'job_id\tcard_snapshot\toutput_parent\n' > "$manifest"

printf 'Launch directory: %s\nPartition: %s\nQoS: %s\nGPU: %s\nConstraint: %s\n' \
    "$launch_dir" "$PARTITION" "${QOS:-partition default}" "$GPU_GRES" "${GPU_CONSTRAINT:-none}"
printf 'Per job: %s CPUs; %s RAM; time limit %s\n' "$CPUS" "$MEMORY" "$TIME_LIMIT"

index=0
for card in "${resolved_cards[@]}"; do
    index=$((index + 1))
    printf -v number '%02d' "$index"
    card_file="$(basename -- "$card")"
    card_stem="${card_file%.json}"
    snapshot="$launch_dir/cards/$number.$card_file"
    output_parent="$launch_dir/runs/$number.$card_stem"
    cp -- "$card" "$snapshot"

    sbatch_args=(
        --parsable
        --nodes=1
        --ntasks=1
        "--partition=$PARTITION"
        "--gres=$GPU_GRES"
        "--cpus-per-task=$CPUS"
        "--mem=$MEMORY"
        "--time=$TIME_LIMIT"
        "--job-name=agc.$SPLIT.$TASK.$card_stem"
        "--chdir=$REPO"
        "--output=$LOG_DIR/$number.$card_stem.%j.out"
        "--error=$LOG_DIR/$number.$card_stem.%j.err"
        --export=ALL
    )
    [[ -z "$ACCOUNT" ]] || sbatch_args+=("--account=$ACCOUNT")
    [[ -z "$QOS" ]] || sbatch_args+=("--qos=$QOS")
    [[ -z "$GPU_CONSTRAINT" ]] || sbatch_args+=("--constraint=$GPU_CONSTRAINT")
    [[ -z "$EXCLUDE_NODES" ]] || sbatch_args+=("--exclude=$EXCLUDE_NODES")
    sbatch_args+=("${EXTRA_SBATCH_ARGS[@]}")

    if [[ "$DRY_RUN" == true ]]; then
        printf 'Would submit: '
        printf '%q ' sbatch "${sbatch_args[@]}" "$script_path" --worker "$snapshot" "$output_parent"
        printf '\n'
    else
        if ! reply="$(sbatch "${sbatch_args[@]}" "$script_path" --worker "$snapshot" "$output_parent")"; then
            die "Submission failed. Earlier submitted jobs remain listed in $manifest"
        fi
        job_id="${reply%%;*}"
        case "$job_id" in ""|*[!0-9]*) die "Unexpected sbatch response: $reply" ;; esac
        printf '%s\t%s\t%s\n' "$job_id" "$snapshot" "$output_parent" >> "$manifest"
        printf 'Submitted %s: %s\n' "$job_id" "$card_file"
    fi
done

if [[ "$DRY_RUN" == true ]]; then
    printf 'Preview complete. No jobs were submitted.\n'
else
    printf 'Submitted job list: %s\n' "$manifest"
fi
