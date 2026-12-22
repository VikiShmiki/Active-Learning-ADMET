#!/usr/bin/env python3
"""Queue the prospective benchmark in waves within the site's SLURM limits."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

GPU_NAME = "admet_prospective"
ANALYSIS_NAME = "admet_prospective_analysis"
ORDER = [task for seed in range(10) for task in (seed, seed + 10)]
WAVE_SIZE = 4
MAX_ATTEMPTS = 2
JOURNAL = Path("runs/prospective_job_history.jsonl")
POLL_SECONDS = 60


def slurm(*command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()


def note(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S %z')}] {message}", flush=True)


def record(**item):
    with JOURNAL.open("a") as handle:
        handle.write(json.dumps(item) + "\n")
        handle.flush()


def history():
    return [json.loads(line) for line in JOURNAL.read_text().splitlines()] if JOURNAL.exists() else []


def finished(task):
    backend = "mc_dropout" if task < 10 else "deep_ensemble"
    directory = Path("out_prospective") / backend / f"seed{task % 10}"
    return len(list(directory.glob("*/validated.json"))) == 8


def active(job_name):
    return set(slurm("squeue", "--me", "--noheader", f"--name={job_name}", "--format=%F").splitlines())


def states(job_id):
    return dict(line.split("|", 1) for line in slurm(
        "sacct", "-j", job_id, "-X", "-nP", "-o", "JobID,State").splitlines())


def submit(script, array=None):
    command = ["sbatch", "--parsable"]
    if array:
        command.append("--array=" + ",".join(map(str, array)) + "%1")
    job_id = slurm(*command, script).split(";")[0]
    if not job_id.isdigit():
        raise ValueError(f"Unexpected sbatch output {job_id!r}")
    record(kind="submit", job_id=job_id, tasks=array, timestamp=time.time())
    note(f"Submitted {job_id} tasks={array}")
    return job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-wave", type=int, default=WAVE_SIZE, choices=range(1, WAVE_SIZE + 1),
                        help="Reduce the first wave for initial GPU validation.")
    args = parser.parse_args()
    with Path("runs/prospective.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_seen = None
        while True:
            try:
                records = history()
                pending = [task for task in ORDER if not finished(task)]
                live = active(GPU_NAME)
                if live:
                    status = (len(ORDER)-len(pending), tuple(sorted(live)))
                    if last_seen != status:
                        note(f"{status[0]}/20 seed jobs completed; active arrays={status[1]}")
                        last_seen = status
                    time.sleep(POLL_SECONDS)
                    continue
                gpu_runs = [r for r in records if r.get("tasks")]
                analyzed = [r for r in records if r.get("tasks") is None]
                if not pending:
                    if Path("analysis/prospective_protocol/paired_inference.csv").is_file():
                        note("The prospective benchmark and paired analysis are complete.")
                        return
                    if analyzed:
                        job = analyzed[-1]["job_id"]
                        if job in active(ANALYSIS_NAME):
                            time.sleep(POLL_SECONDS)
                            continue
                        raise SystemExit(f"Analysis job {job} ended without its final table. Check its log.")
                    submit("slurm/prospective/analyze.sbatch")
                    continue

                runnable = []
                waiting_for_accounting = False
                wave_states = {}
                for task in pending:
                    attempts = [r for r in gpu_runs if task in r["tasks"]]
                    if attempts:
                        job = attempts[-1]["job_id"]
                        if job not in wave_states:
                            wave_states[job] = states(job)
                        task_state = wave_states[job].get(f"{job}_{task}", "")
                        if not task_state:
                            waiting_for_accounting = True
                            continue
                        if task_state.startswith("CANCELLED") or len(attempts) >= MAX_ATTEMPTS:
                            continue
                    runnable.append(task)
                if not runnable:
                    if waiting_for_accounting:
                        time.sleep(POLL_SECONDS)
                        continue
                    raise SystemExit(f"Unfinished tasks requiring review: {pending}")
                limit = args.first_wave if not gpu_runs else WAVE_SIZE
                submit("slurm/prospective/run_seed.sbatch", runnable[:limit])
            except subprocess.CalledProcessError as exc:
                note(f"SLURM command failed with exit {exc.returncode}: {exc.output.strip()}")
                time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
