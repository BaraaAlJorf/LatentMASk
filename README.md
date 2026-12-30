# AgentiController

Clinical prediction using modality agents, learned communication vectors and the selected baseline methods.

| Location | Purpose |
| --- | --- |
| `main.py` | Training and inference entry point |
| `arguments.py` | Command line settings |
| `agent_architectures.py` | Card validation and agent execution |
| `tools.py` | Agent tools, proposal vectors and all baseline implementations |
| `training.py` | Proposal training, baseline training, target preparation and optimization |
| `backbones.py` | Native model loading and continuous input support |
| `evaluation.py` | Prediction metrics |
| `Scripts/` | Two self-contained submission shell scripts and `rebalance.py` |
| `System_Cards/` | Current proposal, ablation and baseline cards |
| `data/` | Only `create_mortality.py`, `create_los.py` and `data_utils.py` |

## Submit experiments

From the repo root, inspect the plans:

```bash
bash Scripts/submit_baselines.sh --dry-run
bash Scripts/submit_ablations.sh --dry-run
```

Submit both shell scripts through Slurm:

```bash
sbatch Scripts/submit_baselines.sh
sbatch Scripts/submit_ablations.sh
```

Each script lists its cards and `main.py --system_card` calls explicitly. Each validates its plan, submits the complete graph with Slurm `afterok` dependencies, and exits. Slurm starts later stages after successful parents and cancels jobs with failed dependencies. There is no persistent CPU controller. Generated job scripts, logs and the submission ledger live under `results/experiment_submissions/`. Both scripts are independent of `rebalance.py`.

Direct launch with `bash Scripts/submit_baselines.sh` and `bash Scripts/submit_ablations.sh` also works. Rerunning an unchanged selection reuses recorded job IDs instead of duplicating submissions. A known submission rejection can be retried for the remaining jobs. An uncertain submission requires inspecting Slurm before retrying.

| Selection | GPU experiment jobs |
| --- | ---: |
| Six baseline families, full matrix | 1,020 |
| Vanilla proposal, full matrix | 1,080 |
| Five ablations, MIMIC Mortality48, Qwen 9B, seed 42 | 60 |
| Total | 2,160 |

Both hop counts, 1 and 3, are included. The proposal and ablations use five shared learning rate trials followed by validation AUROC selection and one test. Each of the 190 test jobs waits for its five trials, selects by validation AUROC at startup, then runs inference. No separate selection jobs are submitted. The baseline total includes 30 target preparation jobs, 450 training stages and 540 tests. Using `sbatch` for the two launchers adds two short submission jobs; direct `bash` launch adds none.

Tasks, backbones, seeds, resource profiles and paths are visible as Bash variables and arrays at the top of each script. Slurm enforces the confirmed limits of 6 Shamout GPUs and 10 regular GPUs. Initial submissions are distributed in that proportion, preferring Shamout on ties. Jobs request one GPU for smaller backbones or two for 26B/27B. Full training retains CPU optimizer/frozen counterpart offloading. Host RAM requests above the A100 nodes' 480 GiB use H100/H200 nodes: 640 GiB for large Interlat/LatCom Stage 2 jobs and 896 GiB for large LatCom Stage 1 jobs, which retain positive and negative receiver graphs for each modality. These are resource reservations, not measured peaks. Plans check card paths and arguments before submitting. Actual model execution and GPU memory fit remain unverified in this workspace.

MIMIC vanilla and MIMIC baselines have scheduling tier 1 (`Nice=0`), MIMIC ablations tier 2 (`Nice=1000`), and INSPIRE/eICU tier 3 (`Nice=10000`). Submissions follow this order while retaining every dependency. These are scheduling preferences; Slurm also considers resource availability, dependencies, age and site policies. They do not create a barrier that leaves usable GPUs idle.

To restore failed or cancelled attempts and submit the missing baseline jobs, run `bash Scripts/submit_baselines.sh --retry-failed`. The launcher checks terminal states through Slurm accounting, preserves failed outputs/logs with their job IDs, and retains the history in the ledger. It refuses to replace a failed parent while a live dependent still points to that old job. Jobs still queued or running are reused.

Walltime is queue specific: `AGENTI_SHAMOUT_TIME=6-00:00:00` and `AGENTI_REGULAR_TIME=3-23:59:00`. The latter is one minute below four days. Lower values can be configured at the top of either script or through these environment variables. Regular requests that reach four days after Slurm rounds seconds up to a minute are rejected before submission.

The baseline `case` statement names all six JSON cards under `System_Cards/Baselines/`. The ablation `case` statement names each card pattern under `System_Cards/Communication_Vectors/`, with `LAYOUT` set to `mimic` or `ehr_dx` and `HOP` set to 1 or 3. Both training and inference calls pass the selected path explicitly through `--system_card "$CARD"`.

Inspect pending jobs and proposed queue changes with `python Scripts/rebalance.py`. Apply the evaluated moves with `python Scripts/rebalance.py --apply`.

Use `python Scripts/rebalance.py --priorities-only --apply` to set the three priority tiers on existing pending jobs without moving queues or changing walltimes. This also works for jobs under a user hold. It batches verified Nice updates and preserves job IDs and dependencies. The default command previews both priorities and queue moves.

The command compares Slurm start estimates for the proposed destination request using `sbatch --test-only`. It changes owned, pending experiment jobs using one `scontrol update` for QoS and walltime, preserving job IDs, GPU/CPU/memory requests, model commands and dependencies. A move to regular caps the job at `3-23:59:00`; a move to Shamout preserves a shorter existing limit. The preview shows before/after walltimes and flags reductions. It also identifies oversized pending requests already in regular and can reduce their walltime in place without changing QoS. Shortening walltime reduces how long the job may run; it does not reduce its configured training steps or epochs. Running, held and unrelated jobs are left alone. Capacity and pending status are rechecked before each change, and moves observe a ten minute cooldown. The default minimum estimated gain is five minutes. If the current queue has no start estimate because of priority, resources or a QoS limit, a known destination start is reported explicitly as an estimate rather than a measured gain. Unavailable estimates are reported without forcing a queue move. Slurm estimates can change. Rejected updates are reported without cancelling or resubmitting the job.

Filters only narrow the configured scope:

```bash
bash Scripts/submit_ablations.sh --submit \
  --tasks mimic/mortality --models qwen9b --seeds 42 --variants no_self --hops 1
```

Task keys: `mimic/mortality`, `mimic/los`, `inspire/mortality24`, `inspire/aki`, `eicu/mortality24`, `eicu/sepsis`.

Backbone keys: `qwen4b`, `qwen9b`, `qwen27b`, `medgemmaE4B`, `medgemma26b`.

## Data

ICU LOS splits go in `/scratch/baj321/MedAgent/datasets/los_multimodal_dataset_splits/`, named `train.jsonl`, `val.jsonl` and `test.jsonl`. Mortality splits remain in the separate `multimodal_dataset_splits/` directory. Existing LOS files use the user confirmed ICU stay definition embedded in `data/data_utils.py`.

Critical-MM uses EHR and diagnoses from the configured INSPIRE/eICU cohorts. The supplied diagnosis name mapping is embedded with its original checksum in `data/data_utils.py`. `--diagnosis_names_csv builtin` and `--los_label_provenance builtin` use the embedded metadata; custom external files remain supported. Unknown names retain their original code identity. Clinical inputs, patient splits and prediction hour restrictions are preserved.

Run the creators from the repo root with `python -m data.create_mortality` or `python -m data.create_los`. Dataset creation has no duplicate wrappers under `Scripts/`.

## Methods

The proposal trains only directed communication queries, with separate self connections unless ablated. Raw modalities are read initially; subsequent hops process incoming vectors. Training averages each agent's full vocabulary cross entropy. Evaluation averages each agent's Yes/(Yes + No) risk. Gaussian initialization has standard deviation 0.02. All proposal trials share `System_Cards/shared_learning_rates.json` and use validation AUROC for checkpoint and learning rate selection.

Baselines are Single Agent, TextMAS, LatentMAS, Interlat, LatCom and RecursiveMAS. Their tools are in `tools.py`; their training and preparation phases are in `training.py`. Cards record numerical settings and clinical adaptations. Agents are modality experts. LatCom reasons before prediction; the other methods use direct prediction. Target preparation uses training evidence only, once per task/backbone, reused across seeds. LatCom uses separate modalities in Stage 1, combined modalities in Stage 2, and the approved linear Stage 1 loss schedules; the gold source replacement contrast is omitted as declared in its cards.

`System_Cards/Baselines/` has one card per method. Each card has explicit `mimic` and `ehr_dx` layouts and one common training configuration. Single Agent, TextMAS and LatentMAS do not train. Interlat uses the published receiver/adapter learning rate 1e-5 and the official core trainer's cosine schedule; its optional compression stage is not selected. LatCom uses 2e-5 then 1e-5 with cosine decay; one complete pass per stage is a declared clinical budget because the paper does not report epochs. RecursiveMAS uses 5e-4 for inner and outer links, cosine decay and ten warmup updates. Its approved clinical budget is one complete epoch per stage, with one optimizer update per logical batch of two patients, including the final partial batch; it does not use the released fixed 20,000-update budget. The reported learning rates are not demonstrated optimal rates for the new clinical tasks and backbones.

Original adapter definitions from [Interlat](https://github.com/XiaoDu-flying/Interlat) and [RecursiveMAS](https://github.com/RecursiveMAS/RecursiveMAS) are retained. Required third party license notices are embedded in `tools.py`.

## Update an existing checkout

Copy the standalone updater outside the repo and run:

```bash
/scratch/baj321/conda-envs/llama3_env/bin/python /scratch/baj321/update_agentiController.py \
  --apply --confirm-inactive
```

It updates existing core files and retires old source/cards/documentation in place. The default preserves results, checkpoints and dispatcher state. Add `--delete-old-results` only when intentionally clearing old experiment outputs and archives. No persistent backup folder is created; temporary source rollback data is deleted on exit. Clinical inputs, model caches, Git metadata and environment files remain protected. The previous run must be inactive while updating source. Omit `--apply` to inspect a plan. Output folders are created as needed by new experiments.
