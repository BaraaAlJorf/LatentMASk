#!/usr/bin/env bash
# Complete task grid. These branches also work before any earlier updater ran.
run_task_grid() {
    set -euo pipefail
    REPO="/scratch/baj321/agentiController"
    ENV_FILE="${FTC_ENV_FILE:-$REPO/defaults.env}"
    if [[ -f "$ENV_FILE" ]]; then
        set -a
        source "$ENV_FILE"
        set +a
    fi
    # Editable queue and GPU settings.
    CONDA_ENV="/scratch/baj321/conda-envs/llama3_env"
    ACCOUNT="ccs"
    PARTITION="condo"
    QOS="shamout"
    # PARTITION="nvidia"; QOS=""  # Regular queue.
    # QOS="cair"
    GPU_GRES="gpu:a100:1"
    GPU_CONSTRAINT="80g"
    # GPU_GRES="gpu:h100:1"; GPU_CONSTRAINT=""
    # GPU_GRES="gpu:h200:1"; GPU_CONSTRAINT=""
    CPUS=8
    MEMORY="96G"
    TIME_LIMIT="6-00:00:00"
    AUTO_TEST=1
    PYTHON="$CONDA_ENV/bin/python"
    ORIGINAL_DATA="/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits"
    NATIVE_DATA="/scratch/baj321/critical-mm-data/data"
    NATIVE_REPO="/scratch/baj321/critical-mm"
    MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
    MODEL_REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    NUM_TRAIN_SAMPLES="all"
    NUM_VAL_SAMPLES="all"
    NUM_TEST_SAMPLES="all"
    HOURLY_HISTORY_HOURS=25
    CV_REP=0
    FOLD=0
    CHECKPOINT_EVERY_UPDATES=100
    NATIVE_TRACE_EVERY=0          # 0: all training/validation traces. N: every Nth batch.
    BOOTSTRAPS=0                # Metrics only; no bootstrap intervals.
    SEED=42
    CARD_ROOT="$REPO/System_Cards/Latent_Ablations"
    NATIVE_CARDS=(
        "C6_matched_memory_reference.json"
    )
    # Comment out names to select experiments. The native subfolder contains
    # the two native designs with EHR and diagnosis permissions only.
    CARDS=(
        "A1_dynamic_chunk_and_edge_masks.json"
        "A2_static_chunk_and_edge_masks.json"
        "A3_og_two_agents_ce.json"
        "A4_og_three_agents_ce.json"
        "A5_og_unimodal_encoding_ce.json"
        "A6_og_four_agents_ce.json"
        "A7_og_single_agent_ce.json"
        "C1_no_data_mask.json"
        "C2_no_tool_mask.json"
        "C3_no_communication_mask.json"
        "C4_no_prediction_mask.json"
        "C5_no_continuous_tools.json"
        "C6_matched_memory_reference.json"
        "B_LatentMAS_paper_sequential.json"
        "B_LatentMAS_paper_hierarchical.json"
    )
    [[ -x "$PYTHON" ]] || { printf 'Missing Python: %s\n' "$PYTHON" >&2; exit 1; }
    cd "$REPO"
    export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export WANDB_DIR="$REPO/results/wandb"
    if [[ "$1" == --task-worker ]]; then
        [[ "$#" == 7 && -n "${SLURM_JOB_ID:-}" ]] || { printf 'Invalid task worker arguments.\n' >&2; exit 1; }
        launch="$2"; backend="$3"; cohort="$4"; task="$5"; card="$6"; output="$7"
        mkdir -p "$WANDB_DIR"
        common=(--dataset "$backend" --task "$task" --system_card "$card"
            --model_id "$MODEL_ID" --model_revision "$MODEL_REVISION" --dtype bfloat16
            --seed "$SEED" --num_workers 4 --inference_batch_size 1
            --ehr_serialization log --ehr_max_hours all --ece_bins 5 --bootstraps "$BOOTSTRAPS")
        if [[ "$backend" == critical_mm ]]; then
            common+=(--cohort "$cohort" --data_dir "$NATIVE_DATA" --critical_mm_repo "$NATIVE_REPO"
                --modalities ehr dx --cv_rep "$CV_REP" --fold "$FOLD"
                --hourly_history_hours "$HOURLY_HISTORY_HOURS"
                --checkpoint_every_updates "$CHECKPOINT_EVERY_UPDATES" --native_trace_every "$NATIVE_TRACE_EVERY")
        else
            common+=(--data_dir "$ORIGINAL_DATA" --modalities ehr cxr rr ps --ehr_max_lines 500
                --latent_cache_dir "$REPO/results/latent_feature_cache")
        fi
        mode="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["execution_mode"])' "$card")"
        printf 'Job: %s\nBackend: %s\nCohort: %s\nTask: %s\nCard: %s\n' "$SLURM_JOB_ID" "$backend" "$cohort" "$task" "$card"
        if [[ "$mode" == latent_mas_paper ]]; then
            exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode inference --training_method none \
                --split test --num_test_samples "$NUM_TEST_SAMPLES" --output_dir "$output/test"
        fi
        "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode train --training_method latent \
            --train_target information_blocks --num_train_samples "$NUM_TRAIN_SAMPLES" --num_val_samples "$NUM_VAL_SAMPLES" \
            --no-train_complete_cases_only --output_dir "$output/train"
        if [[ "$AUTO_TEST" == 1 ]]; then
            checkpoint="$("$PYTHON" - "$output/train" <<'PY'
import json, sys
from pathlib import Path
pointers = list(Path(sys.argv[1]).glob("*/best_checkpoint.json"))
if len(pointers) != 1:
    raise SystemExit(f"Expected one best-checkpoint pointer, found {len(pointers)}")
print(json.loads(pointers[0].read_text())["checkpoint"])
PY
            )"
            exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode inference --training_method latent \
                --latent_checkpoint "$checkpoint" --split test --num_test_samples "$NUM_TEST_SAMPLES" --output_dir "$output/test"
        fi
        return
    fi
    requested="all"
    case "$1" in
        --all-tasks) shift ;;
        --single-agent) requested="mortality48"; CARDS=("A7_og_single_agent_ce.json"); shift ;;
        --task-phase) [[ "$#" -ge 2 ]] || { printf 'Specify mortality48, mortality24, aki or sepsis.\n' >&2; exit 1; }; requested="$2"; shift 2 ;;
        *) printf 'Use --all-tasks, --single-agent or --task-phase TASK [--dry-run]\n' >&2; exit 1 ;;
    esac
    DRY_RUN=false
    if [[ "${1:-}" == --dry-run && "$#" == 1 ]]; then DRY_RUN=true
    elif [[ "$#" != 0 ]]; then printf 'Unexpected arguments.\n' >&2; exit 1; fi
    case "$requested" in all|mortality48|mortality24|aki|sepsis) ;; *) printf 'Unknown task phase.\n' >&2; exit 1 ;; esac
    [[ -z "${SLURM_JOB_ID:-}" ]] || { printf 'Submit from a login node.\n' >&2; exit 1; }
    mkdir -p "$REPO/results/latent" "$REPO/logs"
    launch="$(mktemp -d "$REPO/results/latent/tasks_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
    mkdir -p "$launch/cards"
    # This metadata-only check reads schemas and row counts, never source rows.
    "$PYTHON" - "$ORIGINAL_DATA" "$NATIVE_DATA" "$NATIVE_REPO" "$requested" "$CV_REP" "$FOLD" > "$launch/task_grid.tsv" <<'PY'
import sys
from pathlib import Path
original, data, repo = map(Path, sys.argv[1:4])
requested = sys.argv[4]
rep, fold = sys.argv[5:7]
print("phase\tbackend\tcohort\ttask\tstatus\treason")
if requested in {"all", "mortality48"}:
    missing = [str(original / f"{split}.jsonl") for split in ("train", "val", "test") if not (original / f"{split}.jsonl").is_file()]
    print("\t".join(["mortality48", "mimic", "mimic", "mortality", "skip" if missing else "ready", "; ".join(missing) or "original four modalities"]))
if requested != "mortality48":
    import pyarrow.parquet as pq
    cohorts = ("omix",)
    for task in ("sepsis",):
        if requested not in {"all", task}:
            continue
        for cohort in cohorts:
            if task == "sepsis" and cohort == "inspire":
                continue
            folder = data / "processed" / task / cohort
            splits = data / "processed/splits_patient" / task / cohort
            required = [folder / f"{x}.parquet" for x in ("sta", "dyn", "outc")]
            required += [splits / f"cv_rep_{rep}_fold_{fold}.parquet", splits / "manifest.json",
                         data / "processed/_modalities" / cohort / "diagnoses" / f"aligned_{task}.parquet",
                         repo / "configs/concepts_loinc.csv", data / "ehrfm/contexts_h/code_vocab.parquet"]
            missing = [str(path) for path in required if not path.is_file()]
            reason = "; ".join(missing)
            if not missing:
                sta = pq.read_schema(folder / "sta.parquet").names
                dyn = pq.read_schema(folder / "dyn.parquet").names
                outc = pq.read_schema(folder / "outc.parquet").names
                split_columns = pq.read_schema(splits / f"cv_rep_{rep}_fold_{fold}.parquet").names
                if not {"stay_id", "patient_id"}.issubset(sta) or not {"stay_id", "hour"}.issubset(dyn):
                    raise SystemExit(f"Unexpected static/dynamic schema for {cohort}/{task}.")
                needed = {"stay_id", "patient_id", "label_value"} | ({"hour"} if task != "mortality24" else set())
                if not needed.issubset(outc) or not {"stay_id", "split"}.issubset(split_columns):
                    raise SystemExit(f"Unexpected label/split schema for {cohort}/{task}.")
                dx = required[5]
                if pq.read_metadata(dx).num_rows == 0:
                    missing.append("empty aligned diagnosis table")
                    reason = "empty aligned diagnosis table"
                else:
                    rows = pq.read_metadata(folder / "outc.parquet").num_rows
                    reason = f"{rows} source outcome rows; ehr+dx; notes disabled"
            print("\t".join([task, "critical_mm", cohort, task, "skip" if missing else "ready", reason]))
PY
    script="$(realpath -- "${BASH_SOURCE[0]}")"
    printf 'job_id\tcohort\ttask\tcard\toutput_parent\n' > "$launch/jobs.tsv"
    jobs=0
    while IFS=$'\t' read -r phase backend cohort task status reason; do
        [[ "$phase" != phase ]] || continue
        if [[ "$status" != ready ]]; then printf 'Skipping %s/%s: %s\n' "$cohort" "$phase" "$reason"; continue; fi
        printf 'Task %s/%s: %s\n' "$cohort" "$phase" "$reason"
        selected_cards=("${CARDS[@]}")
        [[ "$backend" != critical_mm ]] || selected_cards=("${NATIVE_CARDS[@]}")
        for name in "${selected_cards[@]}"; do
            card="$CARD_ROOT/$name"
            [[ "$backend" != critical_mm ]] || card="$CARD_ROOT/Native/$name"
            [[ -f "$card" ]] || { printf 'Missing card: %s\n' "$card" >&2; exit 1; }
            stem="${name%.json}"
            snapshot="$launch/cards/$cohort.$phase.$name"
            output="$launch/$phase/$cohort/$stem"
            cp -- "$card" "$snapshot"
            options=(--parsable --nodes=1 --ntasks=1 "--account=$ACCOUNT" "--partition=$PARTITION"
                "--gres=$GPU_GRES" "--cpus-per-task=$CPUS" "--mem=$MEMORY" "--time=$TIME_LIMIT"
                "--job-name=latent.$cohort.$phase.$stem" "--chdir=$REPO" --export=ALL
                "--output=$REPO/logs/$cohort.$phase.$stem.%j.out" "--error=$REPO/logs/$cohort.$phase.$stem.%j.err")
            [[ -z "$QOS" ]] || options+=("--qos=$QOS")
            [[ -z "$GPU_CONSTRAINT" ]] || options+=("--constraint=$GPU_CONSTRAINT")
            if [[ "$DRY_RUN" == true ]]; then
                printf 'Would submit: '
                printf '%q ' sbatch "${options[@]}" "$script" --task-worker "$launch" "$backend" "$cohort" "$task" "$snapshot" "$output"
                printf '\n'
            else
                reply="$(sbatch "${options[@]}" "$script" --task-worker "$launch" "$backend" "$cohort" "$task" "$snapshot" "$output")"
                job="${reply%%;*}"
                [[ "$job" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$reply" >&2; exit 1; }
                printf '%s\t%s\t%s\t%s\t%s\n' "$job" "$cohort" "$phase" "$snapshot" "$output" >> "$launch/jobs.tsv"
                printf 'Submitted %s: %s/%s/%s\n' "$job" "$cohort" "$phase" "$stem"
            fi
            jobs=$((jobs + 1))
        done
    done < "$launch/task_grid.tsv"
    printf 'Launch: %s\nJobs requested: %s\n' "$launch" "$jobs"
}
case "${1:-}" in
    --all-tasks|--single-agent|--task-phase|--task-worker) run_task_grid "$@"; exit ;;
esac

# New experiments use --ablations or --paper-baselines. With no flag, the
# original five-learning-rate launcher below remains available unchanged.
ablation_main() {
    set -euo pipefail
    REPO="/scratch/baj321/agentiController"
    ENV_FILE="${FTC_ENV_FILE:-$REPO/defaults.env}"
    if [[ -f "$ENV_FILE" ]]; then
        set -a
        source "$ENV_FILE"
        set +a
    fi
    CONDA_ENV="/scratch/baj321/conda-envs/llama3_env"
    ACCOUNT="ccs"
    PARTITION="condo"
    QOS="shamout"
    # PARTITION="nvidia"; QOS=""  # Regular queue.
    # QOS="cair"
    GPU_GRES="gpu:a100:1"
    GPU_CONSTRAINT="80g"
    # GPU_GRES="gpu:h100:1"; GPU_CONSTRAINT=""
    # GPU_GRES="gpu:h200:1"; GPU_CONSTRAINT=""
    CPUS=8
    MEMORY="96G"
    TIME_LIMIT="6-00:00:00"
    AUTO_TEST=1                  # Best validation checkpoint of EACH card.
    TASK="mortality"
    DATASET="mimic"
    DATA_DIR="/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits"
    MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
    MODEL_REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    CACHE_ROOT="$REPO/results/latent_feature_cache"
    CARD_ROOT="$REPO/System_Cards/Latent_Ablations"
    CARDS=(
        "$CARD_ROOT/A1_dynamic_chunk_and_edge_masks.json"
        "$CARD_ROOT/A2_static_chunk_and_edge_masks.json"
        "$CARD_ROOT/A3_og_two_agents_ce.json"
        "$CARD_ROOT/A4_og_three_agents_ce.json"
        "$CARD_ROOT/A5_og_unimodal_encoding_ce.json"
        "$CARD_ROOT/A6_og_four_agents_ce.json"
        "$CARD_ROOT/A7_og_single_agent_ce.json"
        "$CARD_ROOT/C1_no_data_mask.json"
        "$CARD_ROOT/C2_no_tool_mask.json"
        "$CARD_ROOT/C3_no_communication_mask.json"
        "$CARD_ROOT/C4_no_prediction_mask.json"
        "$CARD_ROOT/C5_no_continuous_tools.json"
        "$CARD_ROOT/C6_matched_memory_reference.json"
    )
    PAPER_CARDS=(
        "$CARD_ROOT/B_LatentMAS_paper_sequential.json"
        "$CARD_ROOT/B_LatentMAS_paper_hierarchical.json"
    )
    PYTHON="$CONDA_ENV/bin/python"
    [[ -x "$PYTHON" ]] || { printf 'Missing Python: %s\n' "$PYTHON" >&2; exit 1; }
    cd "$REPO"
    export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export WANDB_DIR="$REPO/results/wandb"
    if [[ "$1" == "--ablation-worker" ]]; then
        [[ "$#" == 3 && -n "${SLURM_JOB_ID:-}" ]] || { printf 'Invalid worker invocation.\n' >&2; exit 1; }
        launch="$2"
        card="$3"
        name="$(basename -- "$card" .json)"
        mkdir -p "$WANDB_DIR"
        common=(--dataset "$DATASET" --task "$TASK" --data_dir "$DATA_DIR"
            --model_id "$MODEL_ID" --model_revision "$MODEL_REVISION" --dtype bfloat16
            --seed 42 --num_workers 4 --inference_batch_size 1
            --ehr_serialization log --ehr_max_hours all --ehr_max_lines 500
            --latent_cache_dir "$CACHE_ROOT" --ece_bins 5 --bootstraps 1000
            --system_card "$card")
        mode="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["execution_mode"])' "$card")"
        printf 'Job: %s\nCard: %s\n' "$SLURM_JOB_ID" "$card"
        if [[ "$mode" == "latent_mas_paper" ]]; then
            exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode inference --training_method none \
                --split test --num_test_samples all --output_dir "$launch/test/$name"
        fi
        "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode train --training_method latent \
            --train_target information_blocks --num_train_samples all --num_val_samples all \
            --no-train_complete_cases_only --output_dir "$launch/train/$name"
        if [[ "$AUTO_TEST" == 1 ]]; then
            checkpoint="$("$PYTHON" - "$launch/train/$name" <<'PY'
import json, sys
from pathlib import Path
pointers = list(Path(sys.argv[1]).glob("*/best_checkpoint.json"))
if len(pointers) != 1:
    raise SystemExit(f"Expected one training result, found {len(pointers)}")
print(json.loads(pointers[0].read_text())["checkpoint"])
PY
            )"
            exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode inference --training_method latent \
                --latent_checkpoint "$checkpoint" --split test --num_test_samples all \
                --output_dir "$launch/test/$name"
        fi
        return
    fi
    DRY_RUN=false
    case "$1" in
        --ablations) ;;
        --paper-baselines) CARDS=("${PAPER_CARDS[@]}") ;;
        *) printf 'Use --ablations or --paper-baselines [--dry-run]\n' >&2; exit 1 ;;
    esac
    if [[ "${2:-}" == --dry-run && "$#" == 2 ]]; then DRY_RUN=true
    elif [[ "$#" != 1 ]]; then printf 'Unexpected arguments.\n' >&2; exit 1; fi
    [[ -z "${SLURM_JOB_ID:-}" ]] || { printf 'Submit from the login node.\n' >&2; exit 1; }
    for card in "${CARDS[@]}"; do [[ -f "$card" ]] || { printf 'Missing card: %s\n' "$card" >&2; exit 1; }; done
    mkdir -p "$REPO/results/latent" "$REPO/logs"
    launch="$(mktemp -d "$REPO/results/latent/ablations_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
    mkdir -p "$launch/cards"
    printf 'job_id\tcard_snapshot\n' > "$launch/jobs.tsv"
    script="$(realpath -- "${BASH_SOURCE[0]}")"
    for card in "${CARDS[@]}"; do
        snapshot="$launch/cards/$(basename -- "$card")"
        cp -- "$card" "$snapshot"
        name="$(basename -- "$card" .json)"
        options=(--parsable --nodes=1 --ntasks=1 "--account=$ACCOUNT" "--partition=$PARTITION"
            "--gres=$GPU_GRES" "--cpus-per-task=$CPUS" "--mem=$MEMORY" "--time=$TIME_LIMIT"
            "--job-name=latent.$name" "--chdir=$REPO" --export=ALL
            "--output=$REPO/logs/$name.%j.out" "--error=$REPO/logs/$name.%j.err")
        [[ -z "$QOS" ]] || options+=("--qos=$QOS")
        [[ -z "$GPU_CONSTRAINT" ]] || options+=("--constraint=$GPU_CONSTRAINT")
        if [[ "$DRY_RUN" == true ]]; then
            printf 'Would submit: '
            printf '%q ' sbatch "${options[@]}" "$script" --ablation-worker "$launch" "$snapshot"
            printf '\n'
        else
            reply="$(sbatch "${options[@]}" "$script" --ablation-worker "$launch" "$snapshot")"
            job="${reply%%;*}"
            [[ "$job" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$reply" >&2; exit 1; }
            printf '%s\t%s\n' "$job" "$snapshot" >> "$launch/jobs.tsv"
            printf 'Submitted %s: %s\n' "$job" "$name"
        fi
    done
    printf 'Launch: %s\n' "$launch"
}
case "${1:-}" in
    --ablations|--paper-baselines|--ablation-worker) ablation_main "$@"; exit ;;
esac

set -euo pipefail

# Run with bash on the login node. One GPU job per learning rate.
# Preview: bash Scripts/submit_latent.sh --dry-run
REPO="/scratch/baj321/agentiController"
ENV_FILE="${FTC_ENV_FILE:-$REPO/defaults.env}"
if [[ -f "$ENV_FILE" ]]; then
    set -a
    source "$ENV_FILE"
    set +a
fi

# Editable resources. These assignments follow defaults.env intentionally.
CONDA_ENV="/scratch/baj321/conda-envs/llama3_env"
ACCOUNT="ccs"
PARTITION="nvidia"
QOS="shamout"
# QOS="cair"
# QOS=""                         # Omit the QoS option.
GPU_GRES="gpu:a100:1"
GPU_CONSTRAINT="80g"
# GPU_GRES="gpu:h100:1"; GPU_CONSTRAINT=""
CPUS=8
MEMORY="96G"
TIME_LIMIT="1-00:00:00"
EXCLUDE_NODES=""
SELECT_PARTITION="compute"
SELECT_QOS=""

TASK="mortality"
DATASET="mimic"
DATA_DIR="/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits"
MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE="bfloat16"
SEED=42
BATCH_SIZE=3
INFERENCE_BATCH_SIZE=3
MAX_DEPTH=3
EPOCHS=20
PATIENCE=3
NUM_WORKERS=4
AUTO_TEST=1
CACHE_ROOT="$REPO/results/latent_feature_cache"

# Same system, five learning rates. The rate is read from each card.
CARDS=(
    "$REPO/System_Cards/Latent/latent_lr_1e-5.json"
    "$REPO/System_Cards/Latent/latent_lr_3e-5.json"
    "$REPO/System_Cards/Latent/latent_lr_1e-4.json"
    "$REPO/System_Cards/Latent/latent_lr_3e-4.json"
    "$REPO/System_Cards/Latent/latent_lr_1e-3.json"
)

PYTHON="$CONDA_ENV/bin/python"
[[ -x "$PYTHON" ]] || { printf 'Missing Python: %s\n' "$PYTHON" >&2; exit 1; }
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_DIR="$REPO/results/wandb"
mkdir -p "$WANDB_DIR"

if [[ "${1:-}" == "--worker" ]]; then
    [[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Worker requires a Slurm job.\n' >&2; exit 1; }
    stage="$2"
    launch="$3"
    if [[ "$stage" == "select" ]]; then
        exec "$PYTHON" -u "$REPO/training.py" select --runs-root "$launch/runs" \
            --output "$launch/selection.json" --expected-trials "${#CARDS[@]}"
    fi
    common=(--dataset "$DATASET" --task "$TASK" --data_dir "$DATA_DIR" \
        --model_id "$MODEL_ID" --dtype "$DTYPE" --seed "$SEED" \
        --num_workers "$NUM_WORKERS" --inference_batch_size "$INFERENCE_BATCH_SIZE" \
        --ehr_serialization log --ehr_max_hours all --max_query_edges "$MAX_DEPTH" \
        --latent_cache_dir "$CACHE_ROOT" --ece_bins 5 --bootstraps 1000)
    if [[ "$stage" == "test" ]]; then
        mapfile -t selected < <("$PYTHON" - "$launch/selection.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
print(value['system_card'])
print(value['checkpoint'])
PY
        )
        [[ "${#selected[@]}" -eq 2 ]] || { printf 'Could not read the selected checkpoint.\n' >&2; exit 1; }
        exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode inference \
            --system_card "${selected[0]}" --latent_checkpoint "${selected[1]}" \
            --split test --num_test_samples all --output_dir "$launch/test"
    fi
    card="$4"
    name="$(basename -- "$card" .json)"
    output="$launch/runs/$name"
    extra=()
    if [[ "$stage" == "cache" ]]; then
        output="$launch/cache_preparation"
        extra+=(--prepare_latent_cache)
    elif [[ "$stage" != "train" ]]; then
        printf 'Unknown worker stage: %s\n' "$stage" >&2; exit 1
    fi
    exec "$PYTHON" -u "$REPO/main.py" "${common[@]}" --mode train \
        --training_method latent --train_target information_blocks --system_card "$card" \
        --num_train_samples all --num_val_samples all --no-train_complete_cases_only \
        --epochs "$EPOCHS" --early_stopping_patience "$PATIENCE" --selection_metric auroc \
        --batch_size "$BATCH_SIZE" --output_dir "$output" "${extra[@]}"
fi

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" && "$#" -eq 1 ]]; then DRY_RUN=true
elif [[ "$#" -ne 0 ]]; then printf 'Use: bash Scripts/submit_latent.sh [--dry-run]\n' >&2; exit 1; fi
[[ -z "${SLURM_JOB_ID:-}" ]] || { printf 'Submit from a login node with bash.\n' >&2; exit 1; }
for card in "${CARDS[@]}"; do [[ -f "$card" ]] || { printf 'Missing card: %s\n' "$card" >&2; exit 1; }; done
for split in train val test; do [[ -f "$DATA_DIR/$split.jsonl" ]] || { printf 'Missing split: %s\n' "$split" >&2; exit 1; }; done
mkdir -p "$REPO/results/latent" "$REPO/logs" "$CACHE_ROOT"
launch="$(mktemp -d "$REPO/results/latent/launch_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
mkdir -p "$launch/cards" "$launch/runs"
manifest="$launch/jobs.tsv"
printf 'stage\tjob_id\tcard\n' > "$manifest"
script="$(realpath -- "${BASH_SOURCE[0]}")"
snapshots=()
for card in "${CARDS[@]}"; do
    target="$launch/cards/$(basename -- "$card")"
    cp -- "$card" "$target"
    snapshots+=("$target")
done

submit() {
    local stage="$1" dependency="$2" card="${3:-}" reply
    local options=(--parsable --nodes=1 --ntasks=1 "--account=$ACCOUNT" \
        "--job-name=latent.$stage" "--chdir=$REPO" --export=ALL \
        "--output=$REPO/logs/latent.$stage.%j.out" "--error=$REPO/logs/latent.$stage.%j.err")
    if [[ "$stage" == "select" ]]; then
        options+=("--partition=$SELECT_PARTITION" --cpus-per-task=1 --mem=4G --time=00:10:00)
        [[ -z "$SELECT_QOS" ]] || options+=("--qos=$SELECT_QOS")
    else
        options+=("--partition=$PARTITION" "--gres=$GPU_GRES" "--cpus-per-task=$CPUS" "--mem=$MEMORY" "--time=$TIME_LIMIT")
        [[ -z "$QOS" ]] || options+=("--qos=$QOS")
        [[ -z "$GPU_CONSTRAINT" ]] || options+=("--constraint=$GPU_CONSTRAINT")
        [[ -z "$EXCLUDE_NODES" ]] || options+=("--exclude=$EXCLUDE_NODES")
    fi
    [[ -z "$dependency" ]] || options+=("--dependency=afterok:$dependency")
    if [[ "$DRY_RUN" == true ]]; then
        printf 'Would submit: ' >&2
        printf '%q ' sbatch "${options[@]}" "$script" --worker "$stage" "$launch" "$card" >&2
        printf '\n' >&2
        reply="preview_$stage"
    else
        reply="$(sbatch "${options[@]}" "$script" --worker "$stage" "$launch" "$card")"
        reply="${reply%%;*}"
        [[ "$reply" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$reply" >&2; exit 1; }
    fi
    printf '%s\t%s\t%s\n' "$stage" "$reply" "$card" >> "$manifest"
    printf 'Submitted %s: %s %s\n' "$reply" "$stage" "${card##*/}" >&2
    printf '%s\n' "$reply"
}
cache_job="$(submit cache "" "${snapshots[0]}")"
dependencies=""
for card in "${snapshots[@]}"; do
    job="$(submit train "$cache_job" "$card")"
    dependencies="${dependencies:+$dependencies:}$job"
done
select_job="$(submit select "$dependencies")"
if [[ "$AUTO_TEST" == 1 ]]; then submit test "$select_job" >/dev/null; fi
printf 'Launch: %s\nJobs: %s\nSelection: %s/selection.json\n' "$launch" "$manifest" "$launch"
