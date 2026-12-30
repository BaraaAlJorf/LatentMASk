#!/usr/bin/env python3
"""Review and rebalance pending experiments between Shamout and regular QoS."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REBALANCE_MIN_GAIN_SECONDS = 300
SUCCESS = {"COMPLETED"}
FAILED = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "BLOCKED"}
QUEUE_TIME_LIMITS = {"shamout": "6-00:00:00", "regular": "3-23:59:00"}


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


def walltime_minutes(value):
    """Compare requested durations at Slurm's whole-minute precision."""
    text = str(value)
    days = 0
    has_days = '-' in text
    if has_days:
        prefix, text = text.split('-', 1)
        days = int(prefix)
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


def queue_time_limit(config, pool):
    value = config['pools'][pool].get('time_limit', QUEUE_TIME_LIMITS[pool])
    minutes = walltime_minutes(value)
    if pool == 'regular' and minutes >= 4 * 1440 or pool == 'shamout' and minutes > 6 * 1440:
        raise ValueError('Invalid configured walltime for ' + pool)
    return value


def current_time_limit(node, config, job=None):
    return ((job or {}).get('time_limit') or node.get('time_limit') or config.get('time')
            or queue_time_limit(config, (job or node)['pool']))


def destination_time_limit(node, pool, config):
    before = current_time_limit(node, config)
    maximum = queue_time_limit(config, pool)
    return before if walltime_minutes(before) <= walltime_minutes(maximum) else maximum


def destination_pool(node, job, config):
    if walltime_minutes(current_time_limit(node, config, job)) > walltime_minutes(queue_time_limit(config, job['pool'])):
        return job['pool']
    return 'regular' if job['pool'] == 'shamout' else 'shamout'

def now() -> str:
    """Use UTC timestamps in machine-readable pipeline state."""
    return datetime.now(timezone.utc).isoformat()


def execute(argv: list[str]) -> subprocess.CompletedProcess:
    """Run Slurm commands as argument lists and preserve their errors."""
    prefix = {"sbatch": "SBATCH_", "squeue": "SQUEUE_", "sacct": "SACCT_"}.get(argv[0])
    env = {key: value for key, value in os.environ.items() if not prefix or not key.startswith(prefix)}
    return subprocess.run(argv, text=True, capture_output=True, timeout=60, env=env)


def atomic_json(path: Path, value: dict) -> None:
    """Keep a recoverable state file after each scheduler action."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def normalize_state(value: str) -> str:
    """Discard Slurm's display suffixes without losing the terminal state."""
    return value.strip().split(" ", 1)[0].rstrip("+")


def read_json(path):
    """Read exact saved configuration or state."""
    return json.loads(Path(path).read_text())


@contextmanager
def state_lock(directory):
    """Serialize queue edits made by either submission entry point."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "state.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
        fcntl.flock(handle, fcntl.LOCK_UN)


def gpu_job_arguments(node, pool, config, script):
    """Estimate the unchanged GPU/CPU/memory request with legal destination walltime."""
    stdout, stderr = script.with_suffix(".out"), script.with_suffix(".err")
    argv = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", "--no-requeue", "--nodes=1", "--ntasks=1",
            "--account=" + config["account"], "--partition=" + config["gpu_partition"],
            "--gres=" + node.get('requested_gres', 'gpu:' + config['gres_type'] + ':' + str(node['gpus'])),
            "--cpus-per-task=" + str(node.get("cpus", 8 * node["gpus"])), "--mem=" + str(node.get("host_memory_gb", 96 * node["gpus"])) + "G",
            "--time=" + destination_time_limit(node, pool, config), "--job-name=ag_" + node["name"],
            "--chdir=" + node["cwd"], "--output=" + str(stdout), "--error=" + str(stderr)]
    priority = experiment_priority(node)
    if priority:
        argv.append('--nice=' + str(priority[1]))
    constraint = node.get('requested_constraint', config.get('constraint'))
    if constraint:
        argv.append('--constraint=' + constraint)
    if config["pools"][pool]["qos"]:
        argv.append("--qos=" + config["pools"][pool]["qos"])
    argv.append(str(script))
    return argv


def gpu_units(value):
    matches = re.findall(r"(?:gres/)?gpu(?::[A-Za-z0-9_.-]+)?:(\d+)", value)
    if not matches and value.strip() not in {"", "N/A", "(null)", "None"}:
        raise ValueError("Cannot interpret requested GPUs: " + value)
    return sum(map(int, matches))


def live_queue(config):
    """Read only the current user's jobs, including requested GPU units."""
    user = os.environ.get("USER")
    if not user:
        raise RuntimeError("USER is unset; cannot inspect owned queue jobs.")
    result = execute(["squeue", "--noheader", "--user", user, "--partition", config["gpu_partition"],
                      "--array", "--states=PENDING,RUNNING,SUSPENDED,COMPLETING,CONFIGURING",
                      "--format=%i|%q|%T|%S|%R|%b|%j|%l|%y"])
    if result.returncode:
        raise RuntimeError("Cannot read queues: " + result.stderr.strip())
    jobs = {}
    for line in result.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) not in {7, 8, 9}:
            raise RuntimeError("Unrecognized queue row: " + line)
        job, qos, status, start, reason, gres, name = parts[:7]
        reason = reason.strip("()")
        jobs[job] = {"job_id": job, "qos": qos, "state": normalize_state(status), "start": start,
                     "reason": reason, "gpus": gpu_units(gres), "name": name,
                     "time_limit": parts[7] if len(parts) >= 8 else None,
                     "nice": int(parts[8]) if len(parts) == 9 else None,
                     "pool": "shamout" if qos == config["pools"]["shamout"]["qos"] else "regular"}
    return jobs


def timestamp(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (ValueError, TypeError):
        return None


def estimate_queue_start(node, pool, config, directory):
    """Ask Slurm about the proposed destination request without submitting a job."""
    argv = gpu_job_arguments(node, pool, config, Path(directory) / "estimate.sh")[:-1]
    argv.remove("--parsable")
    result = execute([argv[0], "--test-only", *argv[1:], "--wrap=true"])
    output = result.stdout + "\n" + result.stderr
    match = re.search(r"\bto start at\s+(\d{4}-\d{2}-\d{2}[T ][0-9:.+\-Z]+)", output)
    start = match[1] if match else None
    epoch = timestamp(start)
    return {"available": result.returncode == 0 and epoch is not None,
            "start": start, "epoch": epoch, "message": output.strip()[-1500:]}


def queue_usage(snapshot, include_pending=True):
    use = {"shamout": 0, "regular": 0}
    for job in snapshot.values():
        if not include_pending and job["state"] == "PENDING":
            continue
        use[job["pool"]] += job["gpus"]
    return use


def move_benefit(job, estimate, minimum_gain):
    if not estimate["available"]:
        return None
    before = timestamp(job["start"])
    if before is None:
        if job["reason"] not in {"Priority", "Resources"} and not job["reason"].startswith("QOS"):
            return None
        return {"seconds_saved": None, "reason": "Destination has a start estimate; current queue has no estimate (" + job["reason"] + ")."}
    gain = before - estimate["epoch"]
    if gain < minimum_gain:
        return None
    return {"seconds_saved": int(gain), "reason": "Earlier estimated start with the same GPU, memory and time request."}


def balance_plan(state, snapshot, estimates, minimum_gain, observed_at=None):
    """Allocate pending moves within both caps, including unrelated user jobs."""
    config = state["config"]
    direct = config.get("protocol") == "direct_slurm_dag_v1"
    used = queue_usage(snapshot, include_pending=not direct)
    candidates, skipped = [], []
    observed_at = time.time() if observed_at is None else observed_at
    for node in state["nodes"].values():
        job = snapshot.get(node.get("job_id"))
        if not job or job["state"] != "PENDING" or node["state"] in SUCCESS | FAILED:
            continue
        if job["name"] != "ag_" + node["name"] or job["gpus"] != node["gpus"]:
            skipped.append({"job_id": job["job_id"], "reason": "Live job identity or GPU request differs from saved experiment."})
            continue
        destination = destination_pool(node, job, config)
        if destination not in node.get("allowed_pools", ["shamout", "regular"]):
            continue
        if observed_at - node.get("last_queue_move_epoch", 0) < 600:
            skipped.append({"job_id": job["job_id"], "reason": "Ten minute cooldown after the previous queue move."})
            continue
        repair = destination == job['pool']
        if (job["reason"].startswith(("JobHeld", "Invalid", "Bad", "Reservation"))
                or job['reason'].startswith('Dependency') and not repair):
            skipped.append({"job_id": job["job_id"], "reason": "Pending reason requires attention: " + job["reason"]})
            continue
        estimate = estimates.get((node["name"], destination), {"available": False})
        before_time = current_time_limit(node, config, job)
        after_time = destination_time_limit({**node, 'pool': job['pool'], 'time_limit': before_time}, destination, config)
        benefit = ({'seconds_saved': None, 'reason': 'Requested walltime exceeds the current queue limit.'}
                   if repair else move_benefit(job, estimate, minimum_gain))
        if benefit is None:
            skipped.append({"job_id": job["job_id"], "reason": "No sufficiently earlier destination estimate."})
            continue
        candidates.append({"node": node["name"], "job_id": job["job_id"], "label": node["label"],
                           'priority_tier': (experiment_priority(node) or (3, 10000))[0],
                           "from": job["pool"], "to": destination, "gpus": node["gpus"],
                           "kind": 'walltime_fix' if repair else 'queue_move',
                           "time_limit_before": before_time, "time_limit_after": after_time,
                           "time_limit_reduced": walltime_minutes(after_time) < walltime_minutes(before_time),
                           "current_estimated_start": job["start"], "destination_estimated_start": estimate.get("start"), **benefit})
    candidates.sort(key=lambda m: (m['kind'] != 'walltime_fix', m['priority_tier'], -(m["seconds_saved"] if m["seconds_saved"] is not None else 0),
                                   m["to"] != "shamout", -m["gpus"], m["job_id"]))
    moves = []
    for move in candidates:
        moving = move['from'] != move['to']
        if moving and used[move["to"]] + move["gpus"] > config["pools"][move["to"]]["gpu_limit"]:
            skipped.append({"job_id": move["job_id"], "reason": "Destination GPU budget is already reserved."})
            continue
        if moving and not direct:
            used[move["from"]] -= move["gpus"]
        if moving:
            used[move["to"]] += move["gpus"]
        moves.append(move)
    return {"moves": moves, "skipped": skipped, "reserved_gpus_before": queue_usage(snapshot, include_pending=not direct), "reserved_gpus_after": used,
            "gpu_limits": {p: v["gpu_limit"] for p, v in config["pools"].items()},
            "capacity_basis": "running requests; Slurm enforces concurrency" if direct else "running and pending reservations",
            "estimates_are_guarantees": False, "running_jobs_moved": 0}


def job_details(job_id):
    result = execute(["scontrol", "--oneliner", "show", "job", job_id])
    if result.returncode:
        raise RuntimeError("Cannot verify job " + job_id + ": " + result.stderr.strip())
    return dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=([^\s]*)", result.stdout))


def check_owned_pending(node, details):
    if (details.get("JobId") != node["job_id"] or details.get("JobName") != "ag_" + node["name"]
            or details.get("UserId", "").split("(", 1)[0] != os.environ.get("USER")):
        raise RuntimeError("Live job ownership or identity differs from the saved experiment.")
    return details.get("JobState") == "PENDING"


def priority_plan(state, snapshot):
    """Classify only this ledger's owned pending experiments, including dependencies."""
    changes, counts, skipped = [], Counter(), []
    for node in state['nodes'].values():
        job = snapshot.get(node.get('job_id'))
        priority = experiment_priority(node)
        if not job or job['state'] != 'PENDING' or not priority:
            continue
        if job['name'] != 'ag_' + node['name'] or job['gpus'] != node['gpus']:
            skipped.append({'job_id': job['job_id'], 'reason': 'Live identity or GPU request differs.'})
            continue
        tier, nice = priority
        counts[str(tier)] += 1
        if job.get('nice') == nice:
            continue
        changes.append({'node': node['name'], 'job_id': job['job_id'], 'label': node['label'],
                        'tier': tier, 'nice_before': job.get('nice'), 'nice_after': nice})
    # Lower other cohorts first, so a partially completed update still favors MIMIC.
    changes.sort(key=lambda change: -change['tier'])
    return {'pending_by_tier': dict(counts), 'changes': changes, 'applied': [], 'skipped': skipped,
            'policy': {'1': 'Main MIMIC (4B/9B/E4B)', '2': 'Qwen9B MIMIC ablations', '3': 'Main external (4B/9B/E4B)',
                       '4': 'Qwen27B scaling (MIMIC)', '5': 'Qwen27B scaling (external)',
                       '6': 'MedGemma26B scaling (MIMIC)', '7': 'MedGemma26B scaling (external)'},
            'nice_by_tier': {'1': 0, '2': 500, '3': 2000, '4': 5000, '5': 6000, '6': 9000, '7': 10000},
            'strict_start_order_guaranteed': False}


def apply_priorities(state, directory, report):
    """Batch absolute Nice updates, verifying current-user identity before each RPC."""
    groups = {}
    for change in report['changes']:
        groups.setdefault(change['nice_after'], []).append(change)
    for nice, group in groups.items():
        for start in range(0, len(group), 50):
            snapshot = live_queue(state['config'])
            batch = []
            for change in group[start:start+50]:
                node = state['nodes'][change['node']]
                job = snapshot.get(node['job_id'])
                if (job and job['state'] == 'PENDING' and job['name'] == 'ag_' + node['name']
                        and job['gpus'] == node['gpus'] and job.get('nice') != nice):
                    batch.append(change)
            if not batch:
                continue
            state['events'].append({'time': now(), 'type': 'priority_update_intent',
                                    'job_ids': [change['job_id'] for change in batch], 'nice': nice})
            atomic_json(directory / 'state.json', state)
            result = execute(['scontrol', 'update', 'JobId=' + ','.join(change['job_id'] for change in batch),
                              'Nice=' + str(nice)])
            verified = live_queue(state['config'])
            unverified = []
            for change in batch:
                node = state['nodes'][change['node']]
                job = verified.get(node['job_id'])
                if not job:
                    # A finished/purged job has no pending priority left to repair.
                    continue
                if job['name'] != 'ag_' + node['name'] or job.get('nice') != nice:
                    unverified.append(node['job_id'])
                    continue
                node.update(priority_tier=change['tier'], nice=nice)
                record = {'time': now(), 'type': 'priority_update', **change}
                state['events'].append(record)
                report['applied'].append(record)
            atomic_json(directory / 'state.json', state)
            if result.returncode:
                raise RuntimeError('Slurm rejected a priority update: ' + result.stderr.strip())
            if unverified:
                raise RuntimeError('Slurm did not retain the requested Nice value for: ' + ','.join(unverified))


def reconcile_queue_moves(state):
    """Recover the actual QoS after an interrupted or ambiguous update."""
    for node in state["nodes"].values():
        move = node.get("queue_move_intent")
        if not move:
            continue
        if node["state"] in SUCCESS | FAILED:
            node.pop("queue_move_intent")
            continue
        try:
            details = job_details(node["job_id"])
        except RuntimeError:
            result = execute(["sacct", "--noheader", "--parsable2", "--jobs", node["job_id"],
                              "--format=JobIDRaw,JobName%64,User,State%40"])
            terminal = None
            if not result.returncode:
                for line in result.stdout.splitlines():
                    fields = line.split("|")
                    if len(fields) >= 4 and fields[:3] == [node["job_id"], "ag_" + node["name"], os.environ.get("USER")]:
                        status = normalize_state(fields[3])
                        if status in SUCCESS | FAILED:
                            terminal = status
            if terminal is None:
                raise
            node["state"] = terminal
            node.pop("queue_move_intent")
            state["events"].append({"time": now(), "type": "queue_move_job_finished", "job_id": node["job_id"], "state": terminal})
            continue
        if (details.get("JobId") != node["job_id"] or details.get("JobName") != "ag_" + node["name"]
                or details.get("UserId", "").split("(", 1)[0] != os.environ.get("USER")):
            raise RuntimeError("Cannot reconcile queue move: live job identity differs.")
        node["pool"] = "shamout" if details.get("QOS") == state["config"]["pools"]["shamout"]["qos"] else "regular"
        if details.get('TimeLimit'):
            node['time_limit'] = details['TimeLimit']
        elif move.get('time_limit_after'):
            raise RuntimeError('Cannot verify the updated walltime for job ' + node['job_id'])
        state["events"].append({"time": now(), "type": "queue_move_reconciled", "job_id": node["job_id"], "pool": node["pool"]})
        node.pop("queue_move_intent")


def rebalance(directory, apply=False, minimum_gain=REBALANCE_MIN_GAIN_SECONDS, priorities_only=False):
    directory = Path(directory).resolve()
    if not (directory / "state.json").is_file():
        raise FileNotFoundError("No saved experiments found. Submit either shell script first.")
    with state_lock(directory):
        state = read_json(directory / "state.json")
        if apply:
            reconcile_queue_moves(state)
            atomic_json(directory / "state.json", state)
        snapshot = live_queue(state["config"])
        priorities = priority_plan(state, snapshot)
        if apply:
            apply_priorities(state, directory, priorities)
        if priorities_only:
            return {'preview': not apply, 'priorities': priorities, 'moves': [], 'applied': [], 'running_jobs_moved': 0}
        estimates, cache = {}, {}
        for node in state["nodes"].values():
            job = snapshot.get(node.get("job_id"))
            if not job or job["state"] != "PENDING" or node["state"] in SUCCESS | FAILED:
                continue
            target = destination_pool(node, job, state['config'])
            probe = {**node, 'pool': job['pool'], 'time_limit': current_time_limit(node, state['config'], job)}
            profile = (target, node["gpus"], node.get("cpus"), node.get("host_memory_gb"), destination_time_limit(probe, target, state['config']), experiment_priority(node))
            if profile not in cache:
                cache[profile] = estimate_queue_start(probe, target, state["config"], directory)
            estimates[node["name"], target] = cache[profile]
        report = balance_plan(state, snapshot, estimates, minimum_gain)
        report.update(applied=[], preview=not apply, priorities=priorities, estimate_profiles=[{"pool": key[0], "gpus": key[1], 'time_limit': key[4], **value} for key, value in cache.items()])
        if apply:
            for proposal in report["moves"]:
                # Refresh estimates and capacities for each action, not just the preview.
                live = live_queue(state["config"])
                # Reserve space for earlier moves that have not started yet.
                capacity_live = {key: dict(value) for key, value in live.items()}
                for previous in report["applied"]:
                    row = capacity_live.get(previous["job_id"])
                    if row and row["state"] == "PENDING":
                        row["state"] = "CONFIGURING"
                node = state["nodes"][proposal["node"]]
                live_job = live.get(node['job_id'])
                if not live_job or live_job['state'] != 'PENDING':
                    continue
                probe = {**node, 'pool': live_job['pool'], 'time_limit': current_time_limit(node, state['config'], live_job)}
                estimate = estimate_queue_start(probe, proposal["to"], state["config"], directory)
                fresh = balance_plan({**state, "nodes": {node["name"]: node}}, capacity_live,
                                     {(node["name"], proposal["to"]): estimate}, minimum_gain)
                if not fresh["moves"] or fresh["moves"][0]["to"] != proposal["to"]:
                    continue
                details = job_details(node["job_id"])
                if not check_owned_pending(node, details):
                    continue
                live_pool = "shamout" if details.get("QOS") == state["config"]["pools"]["shamout"]["qos"] else "regular"
                if live_pool != proposal["from"]:
                    continue
                move = fresh['moves'][0]
                if details.get('TimeLimit') and walltime_minutes(details['TimeLimit']) != walltime_minutes(move['time_limit_before']):
                    continue
                node["queue_move_intent"] = {"from": proposal["from"], "to": proposal["to"],
                                             'time_limit_after': move['time_limit_after'], "created_at": now()}
                atomic_json(directory / "state.json", state)
                command = ['scontrol', 'update', 'JobId=' + node['job_id'], 'TimeLimit=' + move['time_limit_after']]
                if proposal['from'] != proposal['to']:
                    command.append('QOS=' + state['config']['pools'][proposal['to']]['qos'])
                result = execute(command)
                # Preserve the intent until live QoS is verified, even on errors/timeouts.
                reconcile_queue_moves(state)
                if node["pool"] == proposal["to"] and walltime_minutes(node['time_limit']) == walltime_minutes(move['time_limit_after']):
                    node["last_queue_move_epoch"] = time.time()
                    record = {"time": now(), "type": "queue_move", **fresh["moves"][0]}
                    report["applied"].append(record)
                    state["events"].append(record)
                atomic_json(directory / "state.json", state)
                if result.returncode:
                    raise RuntimeError("Slurm rejected the QoS/walltime update; no job was cancelled or resubmitted: " + result.stderr.strip())
                if node["pool"] != proposal["to"] or walltime_minutes(node['time_limit']) != walltime_minutes(move['time_limit_after']):
                    raise RuntimeError("Slurm did not retain the requested QoS/walltime; inspect job " + node["job_id"])
        return report


def rebalance_main(argv=None):
    parser = argparse.ArgumentParser(description="Compare pending jobs across Shamout and regular; preserve running jobs and job IDs.")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "results/experiment_submissions")
    parser.add_argument("--apply", action="store_true", help="Apply pending-job priorities and verified QoS changes; default is preview only.")
    parser.add_argument('--priorities-only', action='store_true', help='Apply or preview the three priority tiers without moving queues or changing walltimes.')
    parser.add_argument('--details', action='store_true', help='Print every planned change instead of a short sample.')
    parser.add_argument("--minimum-gain-minutes", type=float, default=REBALANCE_MIN_GAIN_SECONDS / 60)
    args = parser.parse_args(argv)
    if not 0 <= args.minimum_gain_minutes < 100000:
        parser.error("Minimum gain must be a finite nonnegative number of minutes.")
    report = rebalance(args.state_dir, args.apply, args.minimum_gain_minutes * 60, args.priorities_only)
    if not args.details:
        for section in (report, report.get('priorities', {})):
            for key in ('changes', 'applied', 'skipped'):
                if key in section:
                    section[key + '_count'] = len(section[key])
                    section[key] = section[key][:10]
    print(json.dumps(report, indent=2), flush=True)
    return 0



if __name__ == "__main__":
    try:
        raise SystemExit(rebalance_main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Queue review stopped: {error}", file=sys.stderr)
        raise SystemExit(1)
