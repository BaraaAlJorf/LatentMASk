#!/usr/bin/env python3
"""Resume five latent trials, with one six day Slurm job per learning rate.

Put this file beside main.py. Preview with `python continue_latent.py`.
Replace the previous queued daily continuation chain with:
    python continue_latent.py --replace-queued --submit

Defaults: condo partition, shamout QoS, six days, A100 80 GB, 8 CPUs, 96G RAM.
Seven jobs total: five training jobs, one selection job, and one test job.
Running training jobs are preserved. New training waits for them to finish,
then reads their latest checkpoint. Epoch limit and early stopping are kept.
"""

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def command(args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, text=True,
                          capture_output=True, **kwargs).stdout.strip()


def queue():
    output = command(["squeue", "--user", str(os.getuid()), "--noheader",
                      "--format=%i|%T|%j"])
    return {parts[0].strip(): parts[1].strip() for line in output.splitlines()
            if len(parts := line.split("|", 2)) == 3}


def rows(launch):
    with (launch / "jobs.tsv").open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def lineage_rows(source, repo):
    """Scope replacements to this experiment and its recorded predecessors."""
    manifests, seen, result = [], set(), {}
    current = source
    while current is not None:
        current = current.resolve()
        current.relative_to(repo / "results" / "latent")
        if current in seen:
            raise ValueError("Cycle in continuation launch history.")
        seen.add(current)
        manifests.append(str(current))
        for item in rows(current):
            if item["stage"] not in {"train", "select", "test"}:
                continue
            job = item["job_id"]
            if not job.isdigit():
                raise ValueError(f"Invalid job ID in {current / 'jobs.tsv'}: {job}")
            if job in result and result[job] != item:
                raise ValueError(f"Conflicting manifest entries for job {job}.")
            result[job] = item
        plan = current / "plan.json"
        previous = read(plan).get("source") if plan.exists() else None
        current = Path(previous) if previous else None
    return list(result.values()), manifests


def candidates(roots):
    paths = {path.parent for root in roots
             for path in Path(root).rglob("run_config.json")}
    return sorted(paths, key=lambda path: (path / "run_config.json").stat().st_mtime)


def choose_run(roots):
    runs = candidates(roots)
    completed = [path for path in runs if (path / "training_summary.json").is_file()
                 and read(path / "training_summary.json").get("status") == "completed"]
    if completed:
        return completed[-1], True
    if runs and (runs[-1] / "training_failure.json").exists():
        raise RuntimeError(f"A training error needs attention: {runs[-1] / 'training_failure.json'}")
    saved = [path for path in runs if (path / "last.pt").is_file()]
    if not saved:
        raise RuntimeError("No last.pt found. An unfinished first epoch cannot be restored. "
                           f"Checked: {roots}")
    return max(saved, key=lambda path: (path / "last.pt").stat().st_mtime), False


def load_parser(repo):
    spec = importlib.util.spec_from_file_location("saved_arguments", repo / "arguments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.args_parser()


def restored_args(repo, config, overrides):
    """Recreate supported CLI options from saved settings, including booleans."""
    values = {**config, **overrides}
    result = []
    for action in load_parser(repo)._actions:
        if action.dest == "help" or action.dest not in values:
            continue
        value = values[action.dest]
        if value is None:
            continue
        options = [x for x in action.option_strings if x.startswith("--")]
        if not options:
            continue
        positive = next((x for x in options if not x.startswith("--no-")), options[0])
        if isinstance(action, argparse.BooleanOptionalAction):
            result.append(positive if value else next(x for x in options if x.startswith("--no-")))
        elif isinstance(action, argparse._StoreTrueAction):
            if value:
                result.append(positive)
        elif isinstance(action, argparse._StoreFalseAction):
            if not value:
                result.append(positive)
        elif isinstance(value, list):
            result.extend([positive, *(str(x) for x in value)])
        else:
            result.extend([positive, str(value)])
    return result


def completed_reference(source, target, summary=None):
    """Make one small selector entry; retain the actual checkpoint in place."""
    summary = summary or read(source / "training_summary.json")
    if not Path(summary["checkpoint"]).is_file():
        raise FileNotFoundError(summary["checkpoint"])
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("system_card.json", "run_config.json"):
        shutil.copy2(source / filename, target / filename)
    write(target / "training_summary.json", {**summary, "continued_from": str(source)})


def worker(plan_path, stage, trial_name=None, allocation=None):
    plan = read(plan_path)
    repo, launch = Path(plan["repo"]), Path(plan_path).parent
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    if stage == "select":
        os.execv(sys.executable, [sys.executable, "-u", str(repo / "training.py"),
                 "select", "--runs-root", str(launch / "runs"), "--output",
                 str(launch / "selection.json"), "--expected-trials", str(len(plan["trials"]))])
    if stage == "test":
        selection = read(launch / "selection.json")
        config = read(Path(selection["run"]) / "run_config.json")
        overrides = dict(mode="inference", training_method="latent", split="test",
            num_test_samples="all", system_card=selection["system_card"],
            latent_checkpoint=selection["checkpoint"], resume_from_checkpoint=None,
            prepare_latent_cache=False, output_dir=str(launch / "test"), agent_checkpoints=None)
        cli = restored_args(repo, config, overrides)
        os.execv(sys.executable, [sys.executable, "-u", str(repo / "main.py"), *cli])
    trial = next(item for item in plan["trials"] if item["name"] == trial_name)
    allocation = int(allocation)
    roots = trial["sources"] + [str(launch / "work" / trial_name / str(i))
                                for i in range(1, allocation)]
    source, done = choose_run(roots)
    reference = launch / "runs" / trial_name
    final = allocation == plan["allocations"]
    if done:
        print(f"{trial_name}: already completed; preserving {source / 'best.pt'}", flush=True)
        if final:
            completed_reference(source, reference)
        return
    if (source / "training_failure.json").exists():
        raise RuntimeError(f"This trial recorded a Python error. Review it before resuming: "
                           f"{source / 'training_failure.json'}")
    for filename in ("last.pt", "best.pt", "system_card.json"):
        if not (source / filename).is_file():
            raise FileNotFoundError(source / filename)
    # Inspect only on the worker, never import torch on the login node.
    import torch
    saved = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
    if saved.get("protocol") != "latent_information_flow_v1":
        raise ValueError("Unsupported checkpoint protocol.")
    config = read(source / "run_config.json")
    epoch = saved["epoch"]
    patience = config.get("early_stopping_patience", 3)
    finished = epoch >= config["epochs"] or (patience > 0 and saved["stale_epochs"] >= patience)
    if finished:
        summary = dict(status="completed", last_epoch=epoch, best_epoch=saved["best_epoch"],
            best_validation_auroc=saved["best_auc"], learning_rate=saved["metadata"]["learning_rate"],
            checkpoint=str(source / "best.pt"), identity=saved["identity"], training_metadata=saved["metadata"])
        # A timeout can happen after last.pt but before training_summary.json.
        write(source / "training_summary.json", summary)
        if final:
            completed_reference(source, reference, summary)
        print(f"{trial_name}: training already finished at epoch {epoch}.", flush=True)
        return
    del saved
    output = launch / "work" / trial_name / str(allocation)
    overrides = dict(mode="train", training_method="latent", system_card=str(source / "system_card.json"),
        resume_from_checkpoint=str(source / "last.pt"), latent_checkpoint=None,
        prepare_latent_cache=False, output_dir=str(output), agent_checkpoints=None)
    cli = restored_args(repo, config, overrides)
    print(f"{trial_name}: resume after epoch {epoch}, allocation {allocation}/{plan['allocations']}", flush=True)
    print(f"Checkpoint: {source / 'last.pt'}", flush=True)
    subprocess.run([sys.executable, "-u", str(repo / "main.py"), *cli], check=True)
    completed, done = choose_run([output])
    if not done:
        raise RuntimeError("Training exited without a completed summary.")
    if final:
        completed_reference(completed, reference)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--launch", type=Path, help="Source launch; default: latest latent launch.")
    parser.add_argument("--submit", action="store_true", help="Without this, print a preview only.")
    parser.add_argument("--replace-queued", action="store_true",
                        help="Cancel only pending jobs in this experiment's old continuation chain.")
    parser.add_argument("--partition", default="condo")
    parser.add_argument("--qos", default="shamout")
    parser.add_argument("--gpu", default="gpu:a100:1")
    parser.add_argument("--constraint", default="80g")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--mem", default="96G")
    parser.add_argument("--time", default="6-00:00:00")
    parser.add_argument("--account", default="ccs")
    parser.add_argument("--exclude", default="")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("CPUs must be positive.")
    repo = args.repo.expanduser().resolve()
    for filename in ("main.py", "arguments.py", "training.py"):
        if not (repo / filename).is_file():
            raise FileNotFoundError(repo / filename)
    if os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this submission command on a login node.")
    launches = [path.parent for path in (repo / "results" / "latent").glob("*/jobs.tsv")]
    source = args.launch.expanduser().resolve() if args.launch else max(
        launches, key=lambda p: (p / "jobs.tsv").stat().st_mtime, default=None)
    if source is None:
        raise RuntimeError("No latent jobs.tsv found. Supply --launch /path/to/launch.")
    old_rows, manifests = lineage_rows(source, repo)
    states = queue()
    if not args.replace_queued and (source / "plan.json").exists() and any(
            item["stage"] == "train" and item["job_id"] in states for item in old_rows):
        raise RuntimeError(f"A continuation chain is already active: {source}. "
                           "Use --replace-queued to replace its pending jobs.")
    for item in old_rows:
        if item["stage"] in {"select", "test"} and states.get(item["job_id"]) not in {None, "PENDING"}:
            raise RuntimeError("Selection or testing has started. No continuation was submitted.")
    if (source / "plan.json").exists():
        previous = read(source / "plan.json")
        trials = [{**item, "sources": item["sources"] + [str(source / "work" / item["name"])]}
                  for item in previous["trials"]]
    else:
        trials = [{"name": Path(item["card"]).stem, "card": item["card"],
                   "sources": [str(source / "runs" / Path(item["card"]).stem)]}
                  for item in rows(source) if item["stage"] == "train"]
    if len(trials) != 5 or len({item["name"] for item in trials}) != 5:
        raise RuntimeError("Expected exactly five distinct latent learning rate trials.")
    print(f"Source launch: {source}")
    print("Running training jobs will be left untouched.")
    for trial in trials:
        runs = candidates(trial["sources"])
        if not runs:
            raise RuntimeError(f"No run_config.json yet for {trial['name']}; retry after that trial starts.")
        checkpointed = [path for path in runs if (path / "last.pt").exists()]
        latest = max(checkpointed, key=lambda p: (p / "last.pt").stat().st_mtime) if checkpointed else runs[-1]
        best = read(latest / "best_checkpoint.json") if (latest / "best_checkpoint.json").exists() else {}
        print(f"  {trial['name']}: last.pt={'yes' if checkpointed else 'not yet'}; "
              f"best={best.get('validation_auroc', best.get('best_validation_auroc', 'see run'))}")
    pending = [item["job_id"] for item in old_rows
               if (args.replace_queued or item["stage"] in {"select", "test"})
               and states.get(item["job_id"]) == "PENDING"]
    print(f"Pending experiment jobs to replace: {pending}")
    print(f"Five training jobs + one selection + one test. Partition: {args.partition}; time: {args.time}; "
          f"GPU: {args.gpu}; constraint: {args.constraint}; QoS: {args.qos or 'partition default'}")
    if not args.submit:
        print("Preview only. Add --submit to submit continuations.")
        return
    marker = source / "replacement.json" if args.replace_queued else source / "continuation.json"
    if marker.exists():
        raise RuntimeError(f"A continuation was already submitted: {read(marker)}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    launch = Path(tempfile.mkdtemp(prefix=f"continue_{stamp}_", dir=repo / "results" / "latent"))
    plan = dict(repo=str(repo), source=str(source), allocations=1, trials=trials,
                source_manifests=manifests,
                resources={name: getattr(args, name) for name in
                           ("partition", "qos", "time", "gpu", "constraint", "cpus", "mem")})
    write(launch / "plan.json", plan)
    logs = repo / "logs"
    logs.mkdir(exist_ok=True)
    # Snapshot this helper so later edits cannot change already queued workers.
    helper = launch / "continue_latent.py"
    shutil.copy2(Path(__file__).resolve(), helper)
    python = Path(sys.executable).resolve()
    # Preserve the selected environment; credentials are sourced on each worker.
    shell = launch / "worker.sh"
    shell.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" +
        f"cd {shlex.quote(str(repo))}\n" +
        'if [[ -f "${FTC_ENV_FILE:-$PWD/defaults.env}" ]]; then\n' +
        '  set -a; source "${FTC_ENV_FILE:-$PWD/defaults.env}"; set +a\nfi\n' +
        'export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false\n' +
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"\n' +
        'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"\n' +
        f"export PYTHONPATH={shlex.quote(str(repo))}${{PYTHONPATH:+:$PYTHONPATH}}\n" +
        f"exec {shlex.quote(str(python))} -u {shlex.quote(str(helper))} --worker " +
        f"{shlex.quote(str(launch / 'plan.json'))} \"$@\"\n")
    manifest = launch / "jobs.tsv"
    manifest.write_text("stage\tjob_id\tcard\n")
    write(marker, {"launch": str(launch), "status": "submitting", "jobs": []})
    submitted = []

    def submit(stage, dependency="", trial=None, allocation=None):
        # Validate all replacement submissions while held, before cancelling old jobs.
        options = ["sbatch", "--parsable", "--hold", "--nodes=1", "--ntasks=1", f"--account={args.account}",
            f"--chdir={repo}", "--export=ALL", f"--job-name=latent.{stage}",
            f"--output={logs}/latent.continue.{stage}.%j.out", f"--error={logs}/latent.continue.{stage}.%j.err"]
        if stage == "select":
            options += ["--partition=compute", "--cpus-per-task=1", "--mem=4G", "--time=00:10:00"]
        else:
            options += [f"--partition={args.partition}", f"--gres={args.gpu}", f"--cpus-per-task={args.cpus}",
                        f"--mem={args.mem}", f"--time={args.time}"]
            for key, value in (("qos", args.qos), ("constraint", args.constraint), ("exclude", args.exclude)):
                if value:
                    options.append(f"--{key}={value}")
        if dependency:
            options.append(f"--dependency={dependency}")
        options += [str(shell), stage]
        if trial:
            options += [trial["name"], str(allocation)]
        job = command(options).split(";", 1)[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch response: {job}")
        submitted.append(job)
        with manifest.open("a") as handle:
            handle.write(f"{stage}\t{job}\t{trial['card'] if trial else ''}\n")
        write(marker, {"launch": str(launch), "status": "submitting", "jobs": submitted})
        print(f"Submitted {job}: {stage} {trial['name'] if trial else ''} {allocation or ''}", flush=True)
        return job

    replaced = False
    try:
        final_jobs = []
        for trial in trials:
            predecessors = [item["job_id"] for item in old_rows if item["stage"] == "train"
                            and Path(item["card"]).stem == trial["name"] and item["job_id"] in states]
            dependency = f"afterany:{':'.join(predecessors)}" if predecessors else ""
            job = submit("train", dependency, trial, 1)
            final_jobs.append(job)
        selected = submit("select", "afterok:" + ":".join(final_jobs))
        submit("test", f"afterok:{selected}")
        # A pending training job that starts during submission is preserved;
        # the held replacement already depends on its eventual termination.
        if pending:
            fresh = queue()
            if any(item["stage"] in {"select", "test"}
                   and fresh.get(item["job_id"]) not in {None, "PENDING"} for item in old_rows):
                raise RuntimeError("Old selection/test started during submission. Review both chains.")
            command(["scancel", "--state=PENDING", *pending])
        replaced = True
        write(marker, {"launch": str(launch), "status": "releasing", "jobs": submitted})
        for job in submitted:
            command(["scontrol", "release", job])
        write(marker, {"launch": str(launch), "status": "submitted", "jobs": submitted,
                       "replaced_pending_jobs": pending})
    except Exception:
        if not replaced and submitted:
            try:
                command(["scancel", "--state=PENDING", *submitted])
                write(marker, {"launch": str(launch), "status": "submission_failed_new_jobs_cancelled", "jobs": submitted})
            except subprocess.CalledProcessError:
                pass
        elif replaced:
            print("Replacement jobs remain available. Release any still held with:", file=sys.stderr)
            for job in submitted:
                print(f"  scontrol release {job}", file=sys.stderr)
        print(f"Submission incomplete. Already submitted jobs are listed in {manifest}.", file=sys.stderr)
        print("Original training jobs were not cancelled.", file=sys.stderr)
        raise
    print(f"\nContinuation launch: {launch}\nJobs: {manifest}\nLogs: {logs}")
    print("One six day job per learning rate. Selection/test run after all five trials complete.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        raise SystemExit(1)
