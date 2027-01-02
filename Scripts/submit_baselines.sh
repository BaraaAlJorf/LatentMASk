#!/usr/bin/env bash
#SBATCH --job-name=ag_submit_baselines
#SBATCH --partition=compute
#SBATCH --account=ccs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
set -euo pipefail
# Run with bash, or use sbatch from the repository root. No CPU controller is started.
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    AGENTI_REPO_DIR="${AGENTI_REPO_DIR:-$SLURM_SUBMIT_DIR}"
else
    AGENTI_REPO_DIR="${AGENTI_REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
fi
cd -- "$AGENTI_REPO_DIR"
AGENTI_REPO_DIR="$PWD"
[[ -f main.py ]] || { printf 'Run from the repository root or set AGENTI_REPO_DIR.\n' >&2; exit 1; }
if [[ -f defaults.env ]]; then set -a; source defaults.env; set +a; fi
AGENTI_PYTHON="${AGENTI_PYTHON:-/scratch/baj321/conda-envs/llama3_env/bin/python}"
AGENTI_ACCOUNT="${AGENTI_ACCOUNT:-ccs}"
AGENTI_GPU_PARTITION="${AGENTI_GPU_PARTITION:-nvidia}"
AGENTI_GRES_TYPE="${AGENTI_GRES_TYPE:-a100}"
AGENTI_CONSTRAINT="${AGENTI_CONSTRAINT:-80g}"
# Queue-specific walltimes: regular must be strictly below four days.
# Scheduling preference (Option C):
#   Tier 1 (nice 0):     Main MIMIC comparisons (qwen4b, qwen9b, medgemmaE4B)
#   Tier 2 (nice 500):   Qwen9B MIMIC ablations & hop3 ablation
#   Tier 3 (nice 2000):  Main external cohorts (qwen4b, qwen9b, medgemmaE4B)
#   Tier 4 (nice 5000):  Qwen27B scaling ablation (MIMIC)
#   Tier 5 (nice 6000):  Qwen27B scaling ablation (external)
#   Tier 6 (nice 9000):  MedGemma26B scaling ablation (MIMIC)
#   Tier 7 (nice 10000): MedGemma26B scaling ablation (external)
# Slurm still controls dependencies, resource eligibility and queue policies.
# Full-training requests above A100's 480 GiB host RAM use H100/H200 nodes.
AGENTI_SHAMOUT_TIME="${AGENTI_SHAMOUT_TIME:-6-00:00:00}"
AGENTI_REGULAR_TIME="${AGENTI_REGULAR_TIME:-3-23:59:00}"
AGENTI_SHAMOUT_QOS="${AGENTI_SHAMOUT_QOS:-shamout}"
AGENTI_REGULAR_QOS="${AGENTI_REGULAR_QOS:-}"
HF_CACHE="${AGENTI_HF_CACHE:-/scratch/baj321/hf_cache}"
CRITICAL_MM_REPO="${AGENTI_CRITICAL_MM_REPO:-/scratch/baj321/critical-mm}"
export AGENTI_REPO_DIR AGENTI_PYTHON AGENTI_ACCOUNT AGENTI_GPU_PARTITION AGENTI_GRES_TYPE
export AGENTI_CONSTRAINT AGENTI_SHAMOUT_TIME AGENTI_REGULAR_TIME AGENTI_SHAMOUT_QOS AGENTI_REGULAR_QOS
[[ -x "$AGENTI_PYTHON" ]] || { printf 'Python executable missing: %s\n' "$AGENTI_PYTHON" >&2; exit 1; }

# Task | dataset | task argument | cohort | modalities | existing input directory | stay-level landmark
TASKS=(
  "mimic/mortality|mimic|mortality||ehr,cxr,rr,ps|/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits|"
  "mimic/los|mimic|los||ehr,cxr,rr,ps|/scratch/baj321/MedAgent/datasets/los_multimodal_dataset_splits|"
  "omix/mortality24|critical_mm|mortality24|omix|ehr,dx|/scratch/baj321/critical-mm-data/data|"
  "inspire/mortality24|critical_mm|mortality24|inspire|ehr,dx|/scratch/baj321/critical-mm-data/data|"
  "nwicu/aki|critical_mm|aki|nwicu|ehr,dx|/scratch/baj321/critical-mm-data/data|24"
  "omix/sepsis|critical_mm|sepsis|omix|ehr,dx|/scratch/baj321/critical-mm-data/data|24"
)
# Key | backbone | frozen GPUs | full training GPUs | full training host RAM GiB
BACKBONES=(
  "qwen4b|Qwen/Qwen3.5-4B|1|1|128"
  "qwen9b|Qwen/Qwen3.5-9B|1|1|224"
  "qwen27b|Qwen/Qwen3.5-27B|2|2|450"
  "medgemmaE4B|google/medgemma-2-E4B-it|1|1|160"
  "medgemma26b|google/medgemma-2-26B-A4B-it|2|2|450"
)
SEEDS=(42 77 273)
HOP_COUNTS=(1 3)
MODE=submit
TASK_FILTER=(); MODEL_FILTER=(); SEED_FILTER=(); METHOD_FILTER=(); VARIANT_FILTER=(); HOP_FILTER=()
while (($#)); do
    case "$1" in
        --dry-run|--preflight) MODE=preview; shift ;;
        --submit|--resume) MODE=submit; shift ;;
        --retry-failed) AGENTI_RETRY_FAILED=1; export AGENTI_RETRY_FAILED; shift ;;
        --write-plan) AGENTI_PLAN_OUT="$2"; export AGENTI_PLAN_OUT; shift 2 ;;
        --tasks|--models|--seeds|--methods|--variants|--hops)
            OPTION="$1"; shift; VALUES=()
            while (($#)) && [[ "$1" != --* ]]; do VALUES+=("$1"); shift; done
            ((${#VALUES[@]})) || { printf 'Missing values for %s\n' "$OPTION" >&2; exit 1; }
            case "$OPTION" in
                --tasks) TASK_FILTER=("${VALUES[@]}") ;; --models) MODEL_FILTER=("${VALUES[@]}") ;;
                --seeds) SEED_FILTER=("${VALUES[@]}") ;; --methods) METHOD_FILTER=("${VALUES[@]}") ;;
                --variants) VARIANT_FILTER=("${VALUES[@]}") ;; --hops) HOP_FILTER=("${VALUES[@]}") ;;
            esac ;;
        --help|-h) printf 'Usage: bash Scripts/submit_baselines.sh [--dry-run] [--retry-failed] [--tasks ...] [--models ...] [--seeds ...] [--methods ... | --variants ...] [--hops ...]\n'; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 1 ;;
    esac
done
matches() { local needle="$1"; shift; (($# == 0)) && return 0; local value; for value in "$@"; do [[ "$needle" == "$value" ]] && return 0; done; return 1; }
TASK_KEYS=(); for ROW in "${TASKS[@]}"; do TASK_KEYS+=("${ROW%%|*}"); done
MODEL_KEYS=(); for ROW in "${BACKBONES[@]}"; do MODEL_KEYS+=("${ROW%%|*}"); done
for VALUE in "${TASK_FILTER[@]}"; do matches "$VALUE" "${TASK_KEYS[@]}" || { printf 'Unknown task: %s\n' "$VALUE" >&2; exit 1; }; done
for VALUE in "${MODEL_FILTER[@]}"; do matches "$VALUE" "${MODEL_KEYS[@]}" || { printf 'Unknown model: %s\n' "$VALUE" >&2; exit 1; }; done
for VALUE in "${SEED_FILTER[@]}"; do matches "$VALUE" "${SEEDS[@]}" || { printf 'Unknown seed: %s\n' "$VALUE" >&2; exit 1; }; done
for VALUE in "${HOP_FILTER[@]}"; do matches "$VALUE" "${HOP_COUNTS[@]}" || { printf 'Unknown hop count: %s\n' "$VALUE" >&2; exit 1; }; done
PLAN="$(mktemp "${TMPDIR:-/tmp}/agenti_plan.XXXXXXXX")"
trap 'rm -f -- "$PLAN"' EXIT
if [[ "$MODE" == submit ]]; then
    mkdir -p results/experiment_submissions
    exec 9>results/experiment_submissions/state.lock
    flock -x 9
fi
# Record the exact visible command below; all records are submitted after validation.
plan_job() {
    local label="$1" phase="$2" card="$3" gpus="$4" cpus="$5" memory="$6" parents="$7" output="$8"
    shift 8
    printf '%s\0' "$label" "$phase" "$card" "$gpus" "$cpus" "$memory" "$parents" "$output" "$#" "$@" >>"$PLAN"
}
common_arguments() {
    IFS=',' read -r -a MODALITIES <<<"$MODALITY_LIST"
    COMMON=(--dataset "$DATASET" --task "$TASK_ARGUMENT" --data_dir "$DATA_DIR"
        --modalities "${MODALITIES[@]}" --model_id "$MODEL_ID" --hf_cache "$HF_CACHE"
        --dtype bfloat16 --seed "$1" --batch_size 3 --inference_batch_size 3 --num_workers 4
        --num_train_samples 500 --num_val_samples 250 --num_test_samples all
        --teacher_max_new_tokens 192 --prepare_batch_size 8
        --no-train_complete_cases_only --ece_bins 5 --bootstraps 0)
    if ((FROZEN_GPUS > 1)); then COMMON+=(--max_memory_per_gpu 30GiB); fi
    if [[ "$TASK_ARGUMENT" == los ]]; then COMMON+=(--los_label_provenance builtin); fi
    if [[ "$DATASET" == critical_mm ]]; then
        COMMON+=(--cohort "$COHORT" --critical_mm_repo "$CRITICAL_MM_REPO" --diagnosis_names_csv builtin)
        if [[ -n "${LANDMARK:-}" ]]; then COMMON+=(--stay_level_landmark "$LANDMARK"); fi
    fi
}

METHODS=(single_agent text_mas latentmas interlat latcom recursivemas)
declare -A BATCH_CACHE=()
for VALUE in "${METHOD_FILTER[@]}"; do matches "$VALUE" "${METHODS[@]}" || { printf 'Unknown method: %s\n' "$VALUE" >&2; exit 1; }; done
((${#VARIANT_FILTER[@]} == 0 && ${#HOP_FILTER[@]} == 0)) || { printf 'Use --methods for baselines.\n' >&2; exit 1; }
for TASK_ROW in "${TASKS[@]}"; do
    IFS='|' read -r TASK_KEY DATASET TASK_ARGUMENT COHORT MODALITY_LIST DATA_DIR LANDMARK <<<"$TASK_ROW"
    matches "$TASK_KEY" "${TASK_FILTER[@]}" || continue
    for MODEL_ROW in "${BACKBONES[@]}"; do
        IFS='|' read -r MODEL_KEY MODEL_ID FROZEN_GPUS FULL_GPUS FULL_MEMORY <<<"$MODEL_ROW"
        matches "$MODEL_KEY" "${MODEL_FILTER[@]}" || continue
        IS_SCALING_MODEL=0
        if [[ "$MODEL_KEY" == qwen27b || "$MODEL_KEY" == medgemma26b ]]; then IS_SCALING_MODEL=1; fi
        PREP_LABEL="baselines/$TASK_KEY/$MODEL_KEY/shared_targets"
        PREP_OUTPUT="$AGENTI_REPO_DIR/results/experiments/shared_baseline_targets/$TASK_KEY/$MODEL_KEY"
        if ((IS_SCALING_MODEL == 0)) || [[ "$DATASET" == mimic ]]; then
            for METHOD in interlat latcom recursivemas; do
                matches "$METHOD" "${METHOD_FILTER[@]}" || continue
                common_arguments 42
                # This card prepares shared training targets once per task/backbone.
                PREP_CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/LatCom.json"
                plan_job "$PREP_LABEL" prepare "$PREP_CARD" "$FROZEN_GPUS" "$((8*FROZEN_GPUS))" "$((96*FROZEN_GPUS))" "" "$PREP_OUTPUT" \
                    "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" \
                    --mode train --training_method baselines --baseline_phase prepare \
                    --system_card "$PREP_CARD" "${COMMON[@]}" --output_dir "$PREP_OUTPUT"
                break
            done
        fi
        for SEED in "${SEEDS[@]}"; do
            matches "$SEED" "${SEED_FILTER[@]}" || continue
            # Table 1 (MIMIC main 4B/9B/E4B) runs all 3 seeds; external cohorts and 26B/27B scaling use seed 42 only.
            if [[ ( "$DATASET" == critical_mm || "$IS_SCALING_MODEL" == 1 ) && "$SEED" != "42" ]]; then continue; fi
            common_arguments "$SEED"
            for METHOD in "${METHODS[@]}"; do
                matches "$METHOD" "${METHOD_FILTER[@]}" || continue
                # Model-size scaling backbones (26B/27B): all baselines (seed 42) on MIMIC; SingleAgent + LatentMAS on external tasks.
                if ((IS_SCALING_MODEL == 1)) && [[ "$DATASET" != mimic && "$METHOD" != single_agent && "$METHOD" != latentmas ]]; then continue; fi
                # Deterministic training-free baselines (greedy decoding) are identical across seeds; run seed 42 only.
                if [[ "$SEED" != "42" && ( "$METHOD" == single_agent || "$METHOD" == text_mas || "$METHOD" == latentmas ) ]]; then continue; fi
                # The baseline card paths are explicit here.
                case "$METHOD" in
                    single_agent) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/SingleAgent.json"; PHASES=() ;;
                    text_mas) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/TextMAS.json"; PHASES=() ;;
                    latentmas) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/LatentMAS.json"; PHASES=() ;;
                    interlat) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/Interlat.json"; PHASES=(interlat) ;;
                    latcom) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/LatCom.json"; PHASES=(latcom_stage1 latcom_stage2) ;;
                    recursivemas) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/RecursiveMAS.json"; PHASES=(recursive_inner recursive_outer) ;;
                esac
                LABEL="baselines/$TASK_KEY/$MODEL_KEY/seed$SEED/$METHOD"
                OUTPUT="$AGENTI_REPO_DIR/results/experiments/$LABEL"
                PARENT=""; INITIAL=()
                ((${#PHASES[@]} == 0)) || PARENT="$PREP_LABEL"
                for PHASE in "${PHASES[@]}"; do
                    GPUS="$FROZEN_GPUS"; CPUS=$((8*GPUS)); MEMORY=$((96*GPUS))
                    case "$PHASE" in interlat|latcom_stage*) GPUS="$FULL_GPUS"; CPUS=$((16*GPUS)); MEMORY="$FULL_MEMORY" ;; esac
                    # Per-modality backward in latcom_stage1 keeps host RAM within FULL_MEMORY (640 GiB).
                    BATCH_KEY="$CARD/$PHASE"
                    BATCH_SIZE="${BATCH_CACHE[$BATCH_KEY]:-}"
                    if [[ -z "$BATCH_SIZE" ]]; then
                        BATCH_SIZE="$("$AGENTI_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["training"][sys.argv[2]]["batch_size"])' "$CARD" "$PHASE")"
                        BATCH_CACHE[$BATCH_KEY]="$BATCH_SIZE"
                    fi
                    plan_job "$LABEL/$PHASE" baseline_train "$CARD" "$GPUS" "$CPUS" "$MEMORY" "$PARENT" "$OUTPUT" \
                        "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" \
                        --mode train --training_method baselines --baseline_phase "$PHASE" \
                        --system_card "$CARD" "${COMMON[@]}" --batch_size "$BATCH_SIZE" \
                        --baseline_targets "$PREP_OUTPUT" "${INITIAL[@]}" --output_dir "$OUTPUT/$PHASE"
                    PARENT="$LABEL/$PHASE"; INITIAL=(--baseline_initial "$OUTPUT/$PHASE")
                done
                CHECKPOINT=(); ((${#PHASES[@]} == 0)) || CHECKPOINT=(--latent_checkpoint "$OUTPUT/${PHASES[${#PHASES[@]}-1]}")
                plan_job "$LABEL/test" test "$CARD" "$FROZEN_GPUS" "$((8*FROZEN_GPUS))" "$((96*FROZEN_GPUS))" "$PARENT" "$OUTPUT" \
                    "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" \
                    --mode inference --training_method none --system_card "$CARD" \
                    "${COMMON[@]}" --split test "${CHECKPOINT[@]}" --output_dir "$OUTPUT/test"
            done
        done
    done
done

# Submit the complete dependency graph once, then exit. Slurm schedules every stage.
"$AGENTI_PYTHON" - "$PLAN" baselines "$MODE" <<'AGENTI_FINITE_SUBMISSION'
"""Finite submission helper embedded after the visible shell card calls."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from collections import Counter


def walltime_minutes(value):
    """Match Slurm's rounding of requested seconds up to whole minutes."""
    text = str(value)
    days = 0
    if '-' in text:
        prefix, text = text.split('-', 1)
        days = int(prefix)
        has_days = True
    else:
        has_days = False
    parts = [int(part) for part in text.split(':')]
    if any(part < 0 for part in parts) or days < 0 or len(parts) > 3:
        raise ValueError('Invalid walltime: ' + str(value))
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2 and not has_days:
        hours, (minutes, seconds) = 0, parts
    elif len(parts) == 2:
        (hours, minutes), seconds = parts, 0
    elif has_days:
        hours, minutes, seconds = parts[0], 0, 0
    else:
        hours, minutes, seconds = 0, parts[0], 0
    if seconds >= 60 or len(parts) == 3 and minutes >= 60:
        raise ValueError('Invalid walltime: ' + str(value))
    result = days * 1440 + hours * 60 + minutes + (seconds + 59) // 60
    if result <= 0:
        raise ValueError('Use a positive finite walltime')
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def experiment_priority(node):
    """Option C tiers: 1 main MIMIC (4B/9B/E4B), 2 Qwen9B MIMIC ablations,
    3 main external (4B/9B/E4B), 4-5 Qwen27B scaling, 6-7 MedGemma26B scaling."""
    parts = node['label'].split('/')
    if len(parts) < 4 or parts[0] not in {'baselines', 'ablations'}:
        return None
    dataset, model = parts[1], parts[3]
    if model == 'medgemma26b':
        return (6, 9000) if dataset == 'mimic' else (7, 10000)
    if model == 'qwen27b':
        return (4, 5000) if dataset == 'mimic' else (5, 6000)
    if dataset != 'mimic':
        return 3, 2000
    if parts[0] == 'baselines' or (len(parts) > 6 and parts[5] == 'proposal' and parts[6] == 'hop1'):
        return 1, 0
    return 2, 500


def gpu_request(node, config):
    # The supplied cluster inventory has 480 GiB on A100 nodes. High-memory
    # H100/H200 nodes can satisfy the unchanged 640 GiB full-training request.
    if node['host_memory_gb'] > 480:
        return 'gpu:' + str(node['gpus']), 'h100|h200'
    return 'gpu:' + config['gres_type'] + ':' + str(node['gpus']), config['constraint']


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def invoke(argv):
    environment = {key: value for key, value in os.environ.items() if not key.startswith(('SBATCH_', 'SACCT_'))}
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, env=environment)


def read_plan(path, root):
    fields = path.read_bytes().decode().split('\0')
    if fields[-1] != '':
        raise ValueError('Submission plan is incomplete')
    fields.pop()
    nodes, seen = [], set()
    position = 0
    while position < len(fields):
        label, phase, card, gpus, cpus, memory, parents, output, count = fields[position:position+9]
        position += 9
        count = int(count)
        command = fields[position:position+count]
        position += count
        if len(command) != count or not command:
            raise ValueError('Submission command is incomplete')
        name = digest(label)[:20]
        if name in seen:
            raise ValueError('Duplicate planned experiment: ' + label)
        seen.add(name)
        card = str(Path(card).resolve())
        if not Path(card).is_file() or command[command.index('--system_card')+1] != card:
            raise ValueError('Missing or inconsistent card: ' + card)
        gpus, cpus, memory = int(gpus), int(cpus), int(memory)
        if gpus not in (1, 2) or cpus < 1 or memory < 1:
            raise ValueError('Invalid resource request for ' + label)
        node = {'name': name, 'label': label, 'phase': 'test' if phase == 'test_select' else phase,
                'select_before_test': phase == 'test_select', 'card': card,
                'card_sha256': hashlib.sha256(Path(card).read_bytes()).hexdigest(),
                'gpus': gpus, 'cpus': cpus, 'host_memory_gb': memory, 'argv': command,
                'cwd': str(root), 'output_root': output,
                'phase_output': command[command.index('--output_dir')+1],
                'depends_on': [digest(parent)[:20] for parent in parents.split('|') if parent]}
        node['definition_sha'] = digest(node)
        # Scheduler preference is mutable metadata, not a new experiment identity.
        node['priority_tier'], node['nice'] = experiment_priority(node)
        nodes.append(node)
    # Parents have the same tier as their children; stable sorting retains each DAG.
    return sorted(nodes, key=lambda node: node['priority_tier'])


def config_from_environment():
    shamout = os.environ['AGENTI_SHAMOUT_TIME']
    regular = os.environ['AGENTI_REGULAR_TIME']
    if walltime_minutes(shamout) > 6 * 1440:
        raise ValueError('Shamout requests may not exceed six days')
    if walltime_minutes(regular) >= 4 * 1440:
        raise ValueError('Regular requests must be strictly below four days, including Slurm minute rounding')
    return {'python': os.environ['AGENTI_PYTHON'], 'account': os.environ['AGENTI_ACCOUNT'],
            'gpu_partition': os.environ['AGENTI_GPU_PARTITION'], 'gres_type': os.environ['AGENTI_GRES_TYPE'],
            'constraint': os.environ['AGENTI_CONSTRAINT'],
            'cpu_partition': 'compute', 'protocol': 'direct_slurm_dag_v1',
            'limits_enforced_by': 'Slurm',
            'pools': {'shamout': {'qos': os.environ['AGENTI_SHAMOUT_QOS'], 'gpu_limit': 6, 'time_limit': shamout},
                      'regular': {'qos': os.environ['AGENTI_REGULAR_QOS'], 'gpu_limit': 12, 'time_limit': regular}}}


def script_text(node, config):
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', 'cd -- ' + shlex.quote(node['cwd'])]
    lines.append('if [[ -z "${CC:-}" ]] && ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1 && [[ -x /share/apps/NYUAD5/gcc/9.2.0/bin/gcc ]]; then export CC=/share/apps/NYUAD5/gcc/9.2.0/bin/gcc; fi')
    if node['select_before_test']:
        # Selection is CPU work at the start of this existing GPU test job.
        root = Path(node['output_root'])
        lines.append(shlex.join([config['python'], str(Path(node['cwd']) / 'training.py'), 'select',
                                 '--runs-root', str(root / 'trials'), '--output', str(root / 'selection.json'),
                                 '--expected-trials', '5']))
    argv = list(node['argv'])
    if node.get('resume_from_checkpoint'):
        argv = [*argv, '--resume_from_checkpoint', node['resume_from_checkpoint']]
    if node.get('resume_predictions'):
        argv = [*argv, '--resume_predictions', node['resume_predictions']]
    lines.append('exec ' + shlex.join(argv))
    return '\n'.join(lines) + '\n'


def success_artifact(node):
    root = Path(node['phase_output'])
    if node['phase'] == 'test':
        return len(list(root.rglob('metrics.json'))) == 1
    filename = 'target_manifest.json' if node['phase'] == 'prepare' else 'training_summary.json'
    matches = list(root.rglob(filename))
    return len(matches) == 1 and json.loads(matches[0].read_text()).get('status') == 'completed'


def old_parent_statuses(nodes, saved):
    needed = {parent for node in nodes if not saved.get(node['name'], {}).get('job_id') for parent in node['depends_on']}
    jobs = [saved[name]['job_id'] for name in needed if saved.get(name, {}).get('job_id')]
    statuses = {}
    for start in range(0, len(jobs), 100):
        result = invoke(['sacct', '--noheader', '--parsable2', '--jobs', ','.join(jobs[start:start+100]),
                         '--format=JobIDRaw,State%40,ExitCode'])
        if result.returncode:
            raise RuntimeError('Cannot verify previously submitted parents: ' + result.stderr.strip())
        for line in result.stdout.splitlines():
            parts = line.split('|')
            if len(parts) >= 3:
                statuses[parts[0]] = (parts[1].split()[0].rstrip('+'), parts[2])
    return statuses


def retry_failed(nodes, state, directory):
    """Retry only accounted terminal attempts; preserve partial outputs and logs."""
    selected = {node['name'] for node in nodes}
    saved = {name: node for name, node in state['nodes'].items() if name in selected and node.get('job_id')}
    statuses = {}
    jobs = [node['job_id'] for node in saved.values()]
    for start in range(0, len(jobs), 100):
        result = invoke(['sacct', '--noheader', '--parsable2', '--jobs', ','.join(jobs[start:start+100]),
                         '--format=JobIDRaw,State%40,ExitCode'])
        if result.returncode:
            raise RuntimeError('Cannot verify failed attempts: ' + result.stderr.strip())
        for line in result.stdout.splitlines():
            fields = line.split('|')
            if len(fields) >= 3:
                statuses[fields[0]] = (fields[1].split()[0].rstrip('+'), fields[2])
    failed_states = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED'}
    retrying = {name for name, node in saved.items() if statuses.get(node['job_id'], ('', ''))[0] in failed_states}
    # Never leave a live child pointing at a replaced parent job ID.
    for node in state['nodes'].values():
        if set(node['depends_on']) & retrying and node.get('job_id') and node['name'] not in retrying:
            status = statuses.get(node['job_id'])
            if not status or status[0] != 'COMPLETED':
                raise RuntimeError('A child is still live or outside this retry selection: ' + node['label'] + '. Retry the complete baseline suite after its failed dependencies are cancelled.')
    # Persist recoverable intent before renaming any failed output.
    for name in retrying:
        node = saved[name]
        node['retry_intent'] = {'job_id': node['job_id'], 'slurm_state': statuses[node['job_id']][0],
                                'exit_code': statuses[node['job_id']][1]}
    save(directory / 'state.json', state)
    for name, node in saved.items():
        intent = node.get('retry_intent')
        if not intent:
            continue
        job = intent['job_id']
        preserved = []
        for value in (node['phase_output'], node.get('stdout'), node.get('stderr')):
            if not value:
                continue
            path = Path(value)
            destination = path.with_name(path.name + '.failed-job-' + job)
            if path.exists():
                if destination.exists():
                    raise FileExistsError('Both failed output and its preserved copy exist: ' + str(path))
                path.rename(destination)
            if destination.exists():
                preserved.append(str(destination))
        attempt = {**intent, 'preserved_paths': preserved}
        node.setdefault('attempts', []).append(attempt)
        node.pop('retry_intent')
        node.pop('job_id')
        node.pop('resume_from_checkpoint', None)
        node.pop('resume_predictions', None)
        preserved_out = Path(node['phase_output']).with_name(Path(node['phase_output']).name + '.failed-job-' + job)
        if node.get('phase') == 'baseline_train':
            if preserved_out.is_dir():
                resume_files = sorted(preserved_out.rglob('resume_state.pt'))
                if len(resume_files) == 1 and (resume_files[0].parent / 'last/baseline_checkpoint.json').is_file():
                    node['resume_from_checkpoint'] = str(resume_files[0].parent.resolve())
        elif node.get('phase') == 'test' and os.environ.get('AGENTI_NO_RESUME_PREDICTIONS') != '1':
            if preserved_out.is_dir() and not list(preserved_out.rglob('metrics.json')):
                pred_files = sorted(preserved_out.rglob('predictions.jsonl'))
                if len(pred_files) == 1 and pred_files[0].stat().st_size > 0:
                    node['resume_predictions'] = str(pred_files[0].resolve())
        node.update(state='RETRY_READY')
        state['events'].append({'type': 'retry_failed_attempt', 'label': node['label'], **attempt})
        save(directory / 'state.json', state)
    return len(retrying)


def submit(nodes, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'config': config, 'nodes': {}, 'events': []}
    if state['config'] != config:
        def without_times(value):
            value = json.loads(json.dumps(value))
            value.pop('time', None)
            for pool in value['pools'].values():
                pool.pop('time_limit', None)
            return value
        if without_times(state['config']) != without_times(config):
            raise ValueError('Submission settings differ from the existing saved ledger')
        for prior in state['nodes'].values():
            previous_time = state['config']['pools'][prior['pool']].get('time_limit', state['config'].get('time'))
            if previous_time and prior.get('job_id'):
                prior.setdefault('time_limit', previous_time)
        state['config'] = config
    all_names = set(state['nodes']) | {node['name'] for node in nodes}
    for node in nodes:
        if set(node['depends_on']) - all_names:
            raise ValueError('Missing parent in submission plan: ' + node['label'])
        old = state['nodes'].get(node['name'])
        if old and (old['definition_sha'] != node['definition_sha'] or old['state'] in {'SUBMISSION_INTENT', 'SUBMISSION_UNCERTAIN'}):
            raise ValueError('Changed or uncertain submission; inspect saved job before retrying: ' + node['label'])
        if not old:
            output = Path(node['phase_output'])
            if output.exists() and any(output.iterdir()):
                raise FileExistsError('Existing output has no matching submission record: ' + str(output))
    if os.environ.get('AGENTI_RETRY_FAILED') == '1':
        retry_failed(nodes, state, directory)
    observed = old_parent_statuses(nodes, state['nodes'])
    queued = Counter()
    for node in state['nodes'].values():
        if node.get('job_id'):
            queued[node['pool']] += node['gpus']
    submitted, reused = 0, 0
    jobs_dir = directory / 'jobs'
    jobs_dir.mkdir(exist_ok=True)
    for node in nodes:
        old = state['nodes'].get(node['name'])
        if old and old.get('job_id'):
            reused += 1
            continue
        dependencies = []
        for parent in node['depends_on']:
            prior = state['nodes'].get(parent)
            if not prior or not prior.get('job_id'):
                raise ValueError('Parent must be submitted before child: ' + node['label'])
            status = observed.get(prior['job_id'])
            if status and status[0] == 'COMPLETED':
                if status[1] != '0:0' or not success_artifact(prior):
                    raise ValueError('Completed parent is missing its successful output: ' + prior['label'])
                continue
            if status and status[0] in {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED'}:
                raise ValueError('Previously submitted parent failed: ' + prior['label'])
            dependencies.append(prior['job_id'])
        # Route high-RAM full-training jobs (>192G) to regular (no QoS RAM cap) so shamout's 960G cap never throttles GPUs.
        if node['host_memory_gb'] > 192:
            pool = 'regular'
        else:
            pool = min(config['pools'], key=lambda name: (queued[name] / config['pools'][name]['gpu_limit'], name != 'shamout'))
        script = jobs_dir / (node['name'] + '.sh')
        script.write_text(script_text(node, config))
        stdout, stderr = script.with_suffix('.out'), script.with_suffix('.err')
        argv = ['sbatch', '--parsable', '--kill-on-invalid-dep=yes', '--no-requeue', '--nodes=1', '--ntasks=1',
                '--account=' + config['account'], '--partition=' + config['gpu_partition'],
                '--gres=' + gpu_request(node, config)[0],
                '--cpus-per-task=' + str(node['cpus']), '--mem=' + str(node['host_memory_gb']) + 'G',
                '--time=' + config['pools'][pool]['time_limit'], '--job-name=ag_' + node['name'], '--chdir=' + node['cwd'],
                '--nice=' + str(node['nice']),
                '--output=' + str(stdout), '--error=' + str(stderr)]
        if gpu_request(node, config)[1]:
            argv.append('--constraint=' + gpu_request(node, config)[1])
        if config['pools'][pool]['qos']:
            argv.append('--qos=' + config['pools'][pool]['qos'])
        if dependencies:
            argv.append('--dependency=afterok:' + ':'.join(dict.fromkeys(dependencies)))
        argv.append(str(script))
        node.update(pool=pool, time_limit=config['pools'][pool]['time_limit'], state='SUBMISSION_INTENT', stdout=str(stdout), stderr=str(stderr))
        node['requested_gres'], node['requested_constraint'] = gpu_request(node, config)
        if old and old.get('attempts'):
            node['attempts'] = old['attempts']
        if old and old.get('resume_from_checkpoint'):
            node['resume_from_checkpoint'] = old['resume_from_checkpoint']
        if old and old.get('resume_predictions'):
            node['resume_predictions'] = old['resume_predictions']
        state['nodes'][node['name']] = node
        save(state_path, state)
        try:
            result = invoke(argv)
            if result.returncode:
                node['state'] = 'SUBMISSION_FAILED'
                raise RuntimeError('Slurm rejected submission: ' + result.stderr.strip())
            job_id = result.stdout.strip().split(';', 1)[0]
            if not job_id.isdigit():
                raise RuntimeError('Ambiguous Slurm response: ' + result.stdout)
            node.update(state='SUBMITTED', job_id=job_id)
            queued[pool] += node['gpus']
            submitted += 1
            print('Submitted ' + job_id + ' [' + pool + '] ' + node['label'] + ' card=' + node['card'], flush=True)
        except BaseException as error:
            if node['state'] == 'SUBMISSION_INTENT':
                node['state'] = 'SUBMISSION_UNCERTAIN'
            node['submission_error'] = str(error)
            raise
        finally:
            save(state_path, state)
    save(state_path, state)
    return {'submitted_gpu_jobs': submitted, 'reused_jobs': reused, 'controller_jobs': 0}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    plan_path, suite, mode = Path(argv[0]), argv[1], argv[2]
    root = Path(os.environ['AGENTI_REPO_DIR']).resolve()
    nodes = read_plan(plan_path, root)
    if not nodes:
        raise ValueError('Empty experiment selection. Check filters and the fixed MIMIC/Qwen 9B/seed 42 ablation scope.')
    config = config_from_environment()
    if os.environ.get('AGENTI_PLAN_OUT'):
        with Path(os.environ['AGENTI_PLAN_OUT']).open('x') as handle:
            json.dump({'nodes': nodes, 'config': config}, handle, indent=2)
    print(json.dumps({'suite': suite, 'gpu_jobs': len(nodes), 'slurm_jobs': len(nodes),
                      'counts': dict(Counter(node['phase'] for node in nodes)),
                      'selection_steps_in_test_jobs': sum(node['select_before_test'] for node in nodes),
                      'pool_gpu_limits': {name: value['gpu_limit'] for name, value in config['pools'].items()},
                      'pool_time_limits': {name: value['time_limit'] for name, value in config['pools'].items()},
                      'priority_tiers': dict(Counter(str(node['priority_tier']) for node in nodes)),
                      'limits_enforced_by': 'Slurm', 'controller_jobs': 0,
                      'card_paths': sorted({node['card'] for node in nodes}), 'blockers': [], 'submitted': False}, indent=2), flush=True)
    if mode == 'submit':
        print(json.dumps(submit(nodes, config, root / 'results/experiment_submissions'), indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print('Submission stopped: ' + str(error), file=sys.stderr)
        raise SystemExit(1)

AGENTI_FINITE_SUBMISSION
