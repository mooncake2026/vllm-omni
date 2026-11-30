"""Summarize sampled GPU processes during closed Hy-Nomas benchmark windows."""

import argparse
import bisect
import gzip
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


PAIRS = {p: {(p, 0), (p, 1)} for p in ("pairA", "pairB", "pairC")}
ASSIGNMENTS = {**PAIRS, "quadAB": PAIRS["pairA"] | PAIRS["pairB"]}
MONITORED = set.union(*PAIRS.values())
ROLES = ("benchmark", "guardian", "other", "unidentified")
POLICIES = {"full", "recent", "uniform", "recent_mix_uniform", "temporal_context"}
NS = 1_000_000_000


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def seconds(ns):
    return round(ns / NS, 3)


def read_samples(paths):
    by_time = {}
    repeats = 0
    for path in paths:
        with open_text(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line, parse_float=Decimal)
                stamp = int(Decimal(str(row["utc"])) * NS)
                if stamp <= 0:
                    raise ValueError("Invalid sample timestamp")
                devices = {}
                for card in row.get("devices", []):
                    key = (card["pair"], card["rank"])
                    if key not in MONITORED or key in devices:
                        raise ValueError("Unknown or repeated device within a sample")
                    roles = [p[0] for p in card["processes"]]
                    if any(role not in ROLES for role in roles):
                        raise ValueError("Unknown process role")
                    devices[key] = Counter(roles)
                if "error" in row and devices:
                    raise ValueError("Sample contains both an error and device observations")
                if stamp in by_time:
                    if devices != by_time[stamp]:
                        raise ValueError("Conflicting device observations with equal timestamps")
                    repeats += 1
                by_time[stamp] = devices
    return sorted(by_time), by_time, repeats


@dataclass
class Job:
    group: str
    start: int
    end: int
    complete: bool
    ticks: int
    steps: int
    seeds: list
    policies: list
    windows: dict
    formal_cell_ids: list
    public_id: str = ""


def read_job(path):
    with open_text(path) as stream:
        raw = json.load(stream)
    cfg = raw["configuration"]
    group = cfg["pair_label"]
    if (raw.get("kind") != "hy_nomas_long_history" or group not in ASSIGNMENTS
            or cfg["sp_size"] != len(ASSIGNMENTS[group])):
        raise ValueError("Unknown benchmark kind or device assignment")
    if any(p not in POLICIES for p in cfg["policies"]):
        raise ValueError("Unknown policy")
    start = int(raw["started_utc_ns"])
    windows = {}
    latest = start
    for phase in ("warmups", "runs"):
        intervals = []
        for row in raw[phase]:
            a, b = int(row["started_utc_ns"]), int(row["ended_utc_ns"])
            if row["phase"] != phase or a < latest or b <= a:
                raise ValueError("Inconsistent or overlapping rollout intervals within one job")
            intervals.append((a, b))
            latest = b
        windows[phase] = intervals
    end = raw.get("ended_utc_ns") or (raw.get("failure") or {}).get("utc_ns") or latest
    if end < latest:
        raise ValueError("Job ends before its completed measurements")
    cell_ids = [(int(row["seed"]), int(row["repeat"]), row["policy"]) for row in raw["runs"]]
    if any(policy not in POLICIES for _, _, policy in cell_ids):
        raise ValueError("Unknown policy in measured cell")
    return Job(group, start, end, bool(raw["complete"]), int(cfg["ticks"]), int(cfg["steps"]),
               list(map(int, cfg["seeds"])), list(cfg["policies"]), windows, cell_ids)


def interval_union(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        elif b > a:
            result.append((a, b))
    return result


def overlap_time(left, right):
    return sum(b - a for a, b in interval_union(
        (max(a, c), min(b, d)) for a, b in left for c, d in right if max(a, c) < min(b, d)
    ))


def interval_slices(all_times, windows):
    for start, end in windows:
        first = bisect.bisect_left(all_times, start)
        last = bisect.bisect_left(all_times, end)
        yield all_times[first:last]


def gap_summary(times):
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"median_gap_s": seconds(statistics.median(gaps)) if gaps else None,
            "max_gap_s": seconds(max(gaps)) if gaps else None}


def tally(times, samples, selected):
    hits, process_views, role_views = Counter(), Counter(), Counter()
    for stamp in times:
        devices = samples[stamp]
        target = [devices[key] for key in selected if key in devices]
        counts = sum(target, Counter())
        hits["device_views"] += len(target)
        hits["complete_device_set"] += len(target) == len(selected)
        hits["missing_devices"] += len(target) < len(selected)
        hits["exactly_one_benchmark_on_every_target_no_other_process"] += (
            len(target) == len(selected) and all(v == {"benchmark": 1} for v in target)
        )
        hits["multiple_benchmarks_on_a_target"] += any(v["benchmark"] > 1 for v in target)
        hits["extra_process_beside_benchmark_on_a_target"] += any(
            v["benchmark"] and sum(v.values()) > 1 for v in target
        )
        hits["guardian_beside_benchmark_on_a_target"] += any(
            v["guardian"] > 0 and v["benchmark"] > 0 for v in target
        )
        hits["other_or_unidentified_beside_benchmark_on_a_target"] += any(
            v["benchmark"] > 0 and (v["other"] > 0 or v["unidentified"] > 0) for v in target
        )
        hits["other_or_unidentified_on_target"] += bool(counts["other"] or counts["unidentified"])
        hits["benchmark_on_other_monitored_devices"] += any(
            v["benchmark"] > 0 for k, v in devices.items() if k not in selected
        )
        for role in ROLES:
            process_views[role] += counts[role]
            role_views[role] += counts[role] > 0
    return {
        "snapshots": len(times), "device_views": hits["device_views"],
        "all_target_devices_sampled": hits["complete_device_set"],
        "missing_target_devices": hits["missing_devices"],
        "snapshots_with_role": {role: role_views[role] for role in ROLES},
        "process_sightings": {role: process_views[role] for role in ROLES},
        "exactly_one_benchmark_on_every_target_no_other_process": hits["exactly_one_benchmark_on_every_target_no_other_process"],
        "multiple_benchmarks_on_a_target": hits["multiple_benchmarks_on_a_target"],
        "extra_process_beside_benchmark_on_a_target": hits["extra_process_beside_benchmark_on_a_target"],
        "guardian_beside_benchmark_on_a_target": hits["guardian_beside_benchmark_on_a_target"],
        "other_or_unidentified_beside_benchmark_on_a_target": hits["other_or_unidentified_beside_benchmark_on_a_target"],
        "other_or_unidentified_on_target": hits["other_or_unidentified_on_target"],
        "benchmark_on_other_monitored_devices": hits["benchmark_on_other_monitored_devices"],
    }


def phase_summary(times, samples, windows, target):
    per_cell = list(interval_slices(times, windows))
    flat = [t for cell in per_cell for t in cell]
    summary = tally(flat, samples, target)
    cell_counts, blind_gaps = [], []
    for (start, end), cell in zip(windows, per_cell):
        valid = [t for t in cell if target.issubset(samples[t])]
        cell_counts.append(len(valid))
        bounds = [start, *valid, end]
        blind_gaps.extend(b - a for a, b in zip(bounds, bounds[1:]))
    summary.update({
        "completed_cells": len(windows),
        "cells_without_complete_snapshot": cell_counts.count(0),
        "range_of_complete_snapshots_per_cell": [min(cell_counts), max(cell_counts)] if cell_counts else None,
        "max_unobserved_interval_in_a_cell_s": seconds(max(blind_gaps)) if blind_gaps else None,
    })
    return summary


def job_summary(job, jobs, times, samples):
    target = ASSIGNMENTS[job.group]
    runs = job.windows["runs"]
    overlaps = []
    combined = {"runs": [], "warmups": []}
    for other in jobs:
        if other is job:
            continue
        other_phases = {phase: overlap_time(runs, w) for phase, w in other.windows.items()}
        if any(other_phases.values()):
            overlaps.append({
                "job": other.public_id, "shared_target_devices": len(target & ASSIGNMENTS[other.group]),
                "formal_run_overlap_s": seconds(other_phases["runs"]),
                "warmup_overlap_s": seconds(other_phases["warmups"]),
            })
        for phase in combined:
            combined[phase].extend(other.windows[phase])
    summary = phase_summary(times, samples, runs, target)
    formal_cells = []
    for cell_id, window in zip(job.formal_cell_ids, runs):
        cell = phase_summary(times, samples, [window], target)
        formal_cells.append([*cell_id, cell["snapshots"], cell["all_target_devices_sampled"],
                             cell["exactly_one_benchmark_on_every_target_no_other_process"],
                             cell["snapshots_with_role"]["guardian"], cell["other_or_unidentified_on_target"],
                             cell["multiple_benchmarks_on_a_target"], cell["max_unobserved_interval_in_a_cell_s"]])
    if not runs:
        statement = "No completed formal rollout."
    elif not summary["all_target_devices_sampled"]:
        statement = "No formal snapshot covered every assigned device."
    else:
        statement = (f'{summary["exactly_one_benchmark_on_every_target_no_other_process"]} of '
                     f'{summary["all_target_devices_sampled"]} complete formal snapshots showed exactly one '
                     'benchmark process and no additional listed process on every assigned device.')
    envelope = [(job.start, job.end)]
    snapshots = next(interval_slices(times, envelope))
    return {
        "id": job.public_id, "assignment": job.group, "complete": job.complete, "ticks": job.ticks,
        "steps": job.steps, "seeds": job.seeds, "policies": job.policies,
        "known_job_envelope": tally(snapshots, samples, target),
        "formal_snapshot_statement": statement, "formal_runs": summary, "formal_cells": formal_cells,
        "warmups": phase_summary(times, samples, job.windows["warmups"], target),
        "formal_run_time_s": seconds(sum(b - a for a, b in runs)),
        "formal_run_time_with_other_formal_runs_s": seconds(overlap_time(runs, interval_union(combined["runs"]))),
        "formal_run_time_with_other_recorded_rollouts_s": seconds(overlap_time(
            runs, interval_union(combined["runs"] + combined["warmups"])
        )),
        "other_recorded_jobs_during_formal_runs": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, action="append", required=True,
                        help="sample_long.py JSONL, optionally gzipped; repeat for disjoint logs")
    parser.add_argument("--output", type=Path, help="write compact JSON here; default stdout")
    parser.add_argument("jobs", nargs="+", type=Path, help="bench_long.py JSON or .json.partial; may be gzipped")
    args = parser.parse_args()
    times, samples, duplicates = read_samples(args.samples)
    jobs = sorted([read_job(p) for p in args.jobs], key=lambda j: (j.start, j.group))
    if len({(j.start, j.group) for j in jobs}) != len(jobs):
        parser.error("Supply each job once, using its final file if available")
    for i, job in enumerate(jobs, 1):
        job.public_id = f"J{i:02}"
    valid_times = [t for t in times if MONITORED.issubset(samples[t])]
    result = {
        "schema_version": 1,
        "method": {
            "window": "For each completed rollout, sample issue times are matched to [earliest rank start, latest rank end). Warmups are separate. An incomplete job ends at its failure or last known completed rollout. In-progress or failed rollouts have no formal interval.",
            "formal_cell_columns": ["seed", "repeat", "policy", "snapshots", "all_target_devices_sampled",
                                    "one_benchmark_alone_on_each_target", "guardian_on_target",
                                    "other_or_unidentified_on_target", "multiple_benchmarks_on_a_target",
                                    "max_unobserved_s_including_edges"],
            "counts": "A snapshot can include multiple processes, devices and roles. Process sightings count device-process observations at each snapshot. The sampler retains role labels only and cannot identify distinct processes across snapshots. Other and unidentified labels are unresolved. The SP4 worker requires the sampler version that recognizes its subdirectory.",
            "gaps": "Whole-log gaps use successive complete six-device snapshots. In-cell unobserved intervals include both cell edges and any failed or missing target-device observations. A cell with zero snapshots contributes its full elapsed duration.",
            "concurrency": "Overlap durations intersect recorded rollout windows of supplied jobs using wall clock. Aggregate durations count overlapping time once. Sampled activity on other monitored devices includes activity outside recorded windows. Idle, model setup, failed jobs and jobs without receipts may also use shared resources.",
            "limits": "The two nvidia-smi queries run sequentially after the logged sampling timestamp. Short-lived processes, timing at cell boundaries, and CPU, I/O or network contention can escape detection.",
        },
        "sampling": {"rows": len(times), "duplicate_issue_times_removed": duplicates,
                     "rows_without_device_observations": sum(not samples[t] for t in times),
                     "complete_six_device_snapshots": len(valid_times), **gap_summary(valid_times),
                     "all_monitored_devices": tally(times, samples, MONITORED)},
        "jobs": [job_summary(job, jobs, times, samples) for job in jobs],
    }
    encoded = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
