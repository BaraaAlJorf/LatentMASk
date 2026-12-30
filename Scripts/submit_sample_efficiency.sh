#!/usr/bin/env bash
# Sample-efficiency ablation on (mimic/mortality, qwen9b, seed 42) across
# N in {10, 50, 100} (N=500 is covered by the main matrix).
# Reuses the N=500 shared prepare teacher target bank and seed-42 selected LR.
set -euo pipefail
AGENTI_REPO_DIR="${AGENTI_REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd -- "$AGENTI_REPO_DIR"
if [[ -f defaults.env ]]; then set -a; source defaults.env; set +a; fi
AGENTI_PYTHON="${AGENTI_PYTHON:-/scratch/baj321/conda-envs/llama3_env/bin/python}"
AGENTI_ACCOUNT="${AGENTI_ACCOUNT:-ccs}"
AGENTI_GPU_PARTITION="${AGENTI_GPU_PARTITION:-nvidia}"
AGENTI_GRES_TYPE="${AGENTI_GRES_TYPE:-a100}"
AGENTI_CONSTRAINT="${AGENTI_CONSTRAINT:-80g}"
AGENTI_QOS="${AGENTI_QOS:-shamout}"
AGENTI_TIME="${AGENTI_TIME:-1-00:00:00}"
HF_CACHE="${AGENTI_HF_CACHE:-/scratch/baj321/hf_cache}"
DATA_DIR="/scratch/baj321/MedAgent/datasets/multimodal_dataset_splits"
MODEL_ID="Qwen/Qwen3.5-9B"
PREP_OUTPUT="$AGENTI_REPO_DIR/results/experiments/shared_baseline_targets/mimic/mortality/qwen9b"
SIZES=(10 50 100)
PREP_DEP=""
SEL_DEP=""
MODE=submit
while (($#)); do
    case "$1" in
        --dry-run) MODE=preview; shift ;;
        --submit) MODE=submit; shift ;;
        --prep-dep) PREP_DEP="$2"; shift 2 ;;
        --sel-dep) SEL_DEP="$2"; shift 2 ;;
        --sizes) shift; SIZES=(); while (($#)) && [[ "$1" != --* ]]; do SIZES+=("$1"); shift; done ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 1 ;;
    esac
done

submit_or_show() {
    local name="$1" mem="$2" dep="$3" outdir="$4"
    shift 4
    mkdir -p "$AGENTI_REPO_DIR/results/experiment_submissions/sample_efficiency"
    local script="$AGENTI_REPO_DIR/results/experiment_submissions/sample_efficiency/${name}.sh"
    {
        printf '#!/usr/bin/env bash\nset -euo pipefail\ncd -- %q\n' "$AGENTI_REPO_DIR"
        printf 'if [[ -z "${CC:-}" ]] && ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1 && [[ -x /share/apps/NYUAD5/gcc/9.2.0/bin/gcc ]]; then export CC=/share/apps/NYUAD5/gcc/9.2.0/bin/gcc; fi\n'
        printf 'exec'
        for arg in "$@"; do printf ' %q' "$arg"; done
        printf '\n'
    } >"$script"
    chmod +x "$script"
    local qos="$AGENTI_QOS"
    if ((mem > 192)); then qos=""; fi
    local args=(sbatch --parsable --kill-on-invalid-dep=yes --no-requeue --nodes=1 --ntasks=1 --account="$AGENTI_ACCOUNT"
        --partition="$AGENTI_GPU_PARTITION" --gres="gpu:${AGENTI_GRES_TYPE}:1" --constraint="$AGENTI_CONSTRAINT"
        --cpus-per-task=8 --mem="${mem}G" --time="$AGENTI_TIME" --nice=500 --job-name="ag_se_${name}"
        --chdir="$AGENTI_REPO_DIR" --output="${script%.sh}.out" --error="${script%.sh}.err")
    [[ -z "$qos" ]] || args+=(--qos="$qos")
    [[ -z "$dep" ]] || args+=(--dependency="afterok:${dep}")
    args+=("$script")
    if [[ "$MODE" == preview ]]; then
        printf '[DRY-RUN] %s -> %s\n' "$name" "$outdir" >&2
        echo "DRY_${name}"
    else
        local jid
        jid="$("${args[@]}" | cut -d';' -f1)"
        printf 'Submitted %s (%s)\n' "$jid" "$name" >&2
        echo "$jid"
    fi
}

COMMON=(--dataset mimic --task mortality --data_dir "$DATA_DIR" --modalities ehr cxr rr ps
    --model_id "$MODEL_ID" --hf_cache "$HF_CACHE" --dtype bfloat16 --seed 42
    --batch_size 3 --inference_batch_size 3 --num_workers 4
    --num_val_samples 250 --num_test_samples all
    --teacher_max_new_tokens 192 --prepare_batch_size 8
    --no-train_complete_cases_only --ece_bins 5 --bootstraps 0)

for N in "${SIZES[@]}"; do
    for HOP in 1; do
        CARD="$AGENTI_REPO_DIR/System_Cards/Communication_Vectors/mimic_proposal_hop${HOP}.json"
        SEL="$AGENTI_REPO_DIR/results/experiments/ablations/mimic/mortality/qwen9b/seed42/proposal/hop${HOP}/selection.json"
        OUT="$AGENTI_REPO_DIR/results/experiments/sample_efficiency/mimic/mortality/qwen9b/seed42/n${N}/proposal/hop${HOP}"
        TID="$(submit_or_show "vec_n${N}_h${HOP}_train" 96 "$SEL_DEP" "$OUT/train" \
            "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" --mode train --training_method vectors \
            --system_card "$CARD" "${COMMON[@]}" --num_train_samples "$N" \
            --learning_rate_manifest "$AGENTI_REPO_DIR/System_Cards/shared_learning_rates.json" \
            --learning_rate_selection "$SEL" --output_dir "$OUT/train")"
        submit_or_show "vec_n${N}_h${HOP}_test" 96 "$TID" "$OUT/test" \
            bash -c 'set -euo pipefail; "$1" "$2/training.py" select --runs-root "$3/train" --output "$3/selection.json" --expected-trials 1; shift 3; exec "$@"' \
            _ "$AGENTI_PYTHON" "$AGENTI_REPO_DIR" "$OUT" \
            "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" --mode inference --training_method none \
            --system_card "$CARD" "${COMMON[@]}" --num_train_samples "$N" --split test \
            --latent_checkpoint "$OUT/selection.json" --output_dir "$OUT/test" >/dev/null
    done
    for METHOD in interlat latcom recursivemas; do
        case "$METHOD" in
            interlat) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/Interlat.json"; PHASES=(interlat); MEM=224 ;;
            latcom) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/LatCom.json"; PHASES=(latcom_stage1 latcom_stage2); MEM=224 ;;
            recursivemas) CARD="$AGENTI_REPO_DIR/System_Cards/Baselines/RecursiveMAS.json"; PHASES=(recursive_inner recursive_outer); MEM=96 ;;
        esac
        OUT="$AGENTI_REPO_DIR/results/experiments/sample_efficiency/mimic/mortality/qwen9b/seed42/n${N}/${METHOD}"
        DEP="$PREP_DEP"; INIT=()
        for PHASE in "${PHASES[@]}"; do
            DEP="$(submit_or_show "${METHOD}_n${N}_${PHASE}" "$MEM" "$DEP" "$OUT/$PHASE" \
                "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" --mode train --training_method baselines \
                --baseline_phase "$PHASE" --system_card "$CARD" "${COMMON[@]}" --num_train_samples "$N" \
                --baseline_targets "$PREP_OUTPUT" "${INIT[@]}" --output_dir "$OUT/$PHASE")"
            INIT=(--baseline_initial "$OUT/$PHASE")
        done
        submit_or_show "${METHOD}_n${N}_test" 96 "$DEP" "$OUT/test" \
            "$AGENTI_PYTHON" "$AGENTI_REPO_DIR/main.py" --mode inference --training_method none \
            --system_card "$CARD" "${COMMON[@]}" --num_train_samples "$N" --split test \
            --latent_checkpoint "$OUT/${PHASES[${#PHASES[@]}-1]}" --output_dir "$OUT/test" >/dev/null
    done
done
