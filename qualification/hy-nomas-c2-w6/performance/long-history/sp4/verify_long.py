# SPDX-License-Identifier: Apache-2.0
"""Recompute closed-session and open-prefix long-history timings from a four-rank SP4 group.

Usage: python verify_long.py RESULT.json [OTHER.json.gz ...] > summary.json
Each ratio comes from a matched pair within a single input file; summaries pool these ratios.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


POLICIES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
BASES, CANDIDATES = POLICIES[:2], POLICIES[2:]
COMMIT = "b7f1c494454eefbb6168e4de3a9417067bef25bb"
SOURCE = "1b612c3d7319fe891759a269a2c22c5001e57c8ad132bf727e9e02d652375f81"
SNAPSHOT = "a1ae04d11ae4ea176d1f76de634c115944f9882d"
WEIGHTS = "514b9e3519d52d209ee56d08657e35cdd44f67987f706744a619c084202fc60f"
BRIDGE = "22b415b4e162e11a7cfbc7593cb0b9bfa33fa0cbbc0fe28fa937f901e21fa310"
HELPER = "c4f4e874ee8b70d4d9bb95db38fb2720cff90ef5e91d703ef760f5bbb9b731b1"
PHYSICAL = ("frame_start", "num_frames", "withheld_frames", "history_tokens", "archive_latent_frames")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value, name):
    check(type(value) in (int, float) and math.isfinite(value) and value > 0, f"invalid {name}")
    return value


def integer(value, name, lower=0):
    check(type(value) is int and value >= lower, f"invalid integer {name}")
    return value


def same(actual, expected, name):
    check(type(actual) in (float, int) and math.isclose(actual, expected, abs_tol=0.02, rel_tol=1e-8),
          f"{name}: recorded {actual}, recomputed {expected}")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def spread(values):
    return {"n": len(values), "median": median(values), "min": min(values), "max": max(values)}


def evaluate_ratio(pairs):
    values = [before / after for before, after in pairs]
    return {**spread(values), "wins": sum(x > 1 for x in values), "ties": sum(x == 1 for x in values),
            "losses": sum(x < 1 for x in values), "baseline_ms": spread([b for b, _ in pairs]),
            "candidate_ms": spread([v for _, v in pairs])}


def workload(doc):
    check(doc["schema_version"] == 1 and doc["kind"] == "hy_nomas_long_history", "unexpected receipt schema")
    cfg, env = doc["configuration"], doc["environment"]
    check(cfg["sp_size"] == 4 and cfg["steps"] in (4, 6, 8), "expected SP4 and supported denoising steps")
    if doc["complete"] or doc["runs"] or doc["warmups"] or "attention_heads" in cfg:
        check(cfg["attention_heads"] == 16 and cfg["attention_heads"] % cfg["sp_size"] == 0 and
              integer(cfg["spatial_tokens_per_frame"], "spatial tokens", 1) % cfg["sp_size"] == 0,
              "invalid four-way native Ulysses partition")
    for key in ("ticks", "width", "height", "frames_per_tick", "history_budget", "repeats_per_seed", "warmup_ticks"):
        integer(cfg[key], key, 1)
    check(0 < len(cfg["seeds"]) == len(set(cfg["seeds"])), "seeds missing or duplicated")
    for seed in cfg["seeds"]:
        integer(seed, "seed")
    policies = cfg["policies"]
    check(0 < len(policies) == len(set(policies)) and set(policies) <= set(POLICIES), "invalid policy list")
    check(fingerprint(cfg["bridge"]) == BRIDGE and cfg["dtype"] == "bfloat16" and cfg["guidance_scale"] == 1,
          "prompt/camera sequence, precision or guidance differs")
    model = cfg["model"]
    check(model["snapshot_from_manifest"] == SNAPSHOT and fingerprint(model["sha256"]) == WEIGHTS,
          "model weights or snapshot differ")
    man = env["verified_source_manifest"]
    check(man["commit"] == COMMIT and man["files_checked"] == 2567 and man["manifest_sha256"] == SOURCE,
          "production source differs")
    gpus = env["gpus"]
    check([g["rank"] for g in gpus] == list(range(cfg["sp_size"])), "incomplete rank hardware")
    for dev in gpus:
        check(dev["name"] and integer(dev["memory_bytes"], "GPU capacity", 1), "missing GPU device properties")
    if any(g.get("uuid") for g in gpus):
        check(all(g.get("uuid") for g in gpus) and len({g["uuid"] for g in gpus}) == cfg["sp_size"], "ambiguous GPU identity")
    for rank in range(cfg["sp_size"]):
        check(gpus[rank]["capability"] and len(gpus[rank]["capability"]) == 2, "GPU capability missing")
    shared = {key: value for key, value in cfg.items() if key not in
              {"model", "bridge", "seeds", "policies", "order_offset", "repeats_per_seed", "pair_label"}}
    runtime = {key: env.get(key) for key in
               ("pytorch", "vllm", "cuda", "driver", "python", "platform", "omp_num_threads", "benchmark_sha256",
                "helper_sha256", "verified_source_manifest")}
    check(env["helper_sha256"] == HELPER and len(env["benchmark_sha256"]) == 64, "unrecognized benchmark helper or missing runner digest")
    runner = Path(__file__).with_name("bench_long.py")
    if runner.exists():
        check(hashlib.sha256(runner.read_bytes()).hexdigest() == env["benchmark_sha256"], "runner SHA-256 mismatch")
    inventory = [{k: d[k] for k in ("name", "rank", "memory_bytes", "capability")} for d in gpus]
    return cfg, gpus, fingerprint([shared, runtime, inventory])


def check_rank(rank, gpu, cfg, expected_n, policy):
    n, f = expected_n, cfg["frames_per_tick"]
    ticks = rank["ticks"]
    check(rank["rank"] == gpu["rank"] and len(ticks) == n, "rank identity or tick count differs")
    positive(rank["wall_ms"], "rank wall")
    clean = rank["cleanup"]
    check(integer(clean["free_blocks_before"], "pool size", 1) == clean["free_blocks_after"] and
          all(integer(clean[k], k) == 0 for k in ("runner_sessions", "pipeline_sessions", "archive_bytes_after_close")),
          "incomplete post-close cleanup")
    pre = rank["preallocated"]
    check(pre["free_blocks"] == clean["free_blocks_before"] and
          0 < pre["allocated_bytes"] <= pre["reserved_bytes"] <= gpu["memory_bytes"], "invalid preallocation")
    cap = rank["capacity"]
    total = cfg["ticks"] * ((f - 1) // 4 + 1)
    expected = dict(max_latent_frames=max(total, cfg["chunk_latent_frames"]), max_total_latent_frames=total,
                    max_segments=cfg["ticks"], max_total_segments=cfg["ticks"], history_budget=cfg["history_budget"],
                    chunk_latent_frames=cfg["chunk_latent_frames"], max_chunk_latent_frames=cfg["max_chunk_latent_frames"])
    for key, value in expected.items():
        check(cap[key] == value, "deployed KV capacity mismatch: " + key)
    for key in ("max_retained_tokens", "max_pending_tokens"):
        integer(cap[key], key, 1)
    check(rank["archive_reference_observed"] is (policy in CANDIDATES and n > 1), "archive lifecycle reference missing")
    clock, emitted, last_payload = 0.0, 0, 0
    for i, tick in enumerate(ticks, 1):
        check(tick["tick"] == i and tick["close"] is (i == n), "unexpected tick number or close flag")
        for key in PHYSICAL:
            integer(tick[key], key)
        check(tick["frame_start"] == emitted, "discontinuous actual emitted frames")
        emitted += tick["num_frames"]
        check(emitted + tick["withheld_frames"] == i * f, "emitted and withheld counts disagree with input")
        check(tick["archive_latent_frames"] == (((f - 1) // 4 + 1) * i if policy in CANDIDATES else 0),
              "archive latent frame count differs")
        payload = integer(tick["archive_payload_bytes"], "archive payload")
        check(payload > last_payload if policy in CANDIDATES else payload == 0, "archive accounting mismatch")
        last_payload = payload
        check(0 < tick["peak_allocated_bytes"] <= tick["peak_reserved_bytes"] <= gpu["memory_bytes"],
              "CUDA allocator counters out of bounds")
        end = positive(tick["cumulative_ms"], "cumulative time")
        start = tick["start_offset_ms"]
        check(start + 0.001 >= clock and (i != 1 or start == 0), "rank clock not monotonic")
        same(end - start, positive(tick["latency_ms"], "tick latency"), "synchronized tick wall")
        clock = end
    check(emitted == n * f and ticks[-1]["withheld_frames"] == 0, "final decoder tail or frames missing")
    same(rank["wall_ms"], clock, "closed rank wall")
    check(rank["ended_utc_ns"] > rank["started_utc_ns"], "invalid timed UTC range")


def check_row(row, cfg, gpus, n):
    pol = row["policy"]
    check(pol in cfg["policies"] and row["seed"] in cfg["seeds"] and row["n_ticks"] == n, "unexpected rollout cell")
    ranks, merged = row["ranks"], row["ticks"]
    check(len(ranks) == len(gpus) == cfg["sp_size"] and len(merged) == n, "incomplete SP4 rollout")
    for rank, gpu in zip(ranks, gpus):
        check_rank(rank, gpu, cfg, n, pol)
    check(all(r["capacity"] == ranks[0]["capacity"] for r in ranks), "rank capacities disagree")
    same(row["wall_ms"], max(r["wall_ms"] for r in ranks), "merged rollout wall")
    check(row["started_utc_ns"] == min(r["started_utc_ns"] for r in ranks) and
          row["ended_utc_ns"] == max(r["ended_utc_ns"] for r in ranks), "merged timestamp mismatch")
    check(max(r["started_utc_ns"] for r in ranks) < min(r["ended_utc_ns"] for r in ranks),
          "SP workers' timed intervals do not overlap")
    for i, merged_tick in enumerate(merged):
        rank_ticks = [rank["ticks"][i] for rank in ranks]
        for key in (*PHYSICAL, "tick", "close"):
            check(all(t[key] == merged_tick[key] for t in rank_ticks), "rank or merged field mismatch: " + key)
        for key in ("latency_ms", "cumulative_ms", "start_offset_ms"):
            same(merged_tick[key], max(t[key] for t in rank_ticks), "merged " + key)
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            check(merged_tick[key] == max(t[key] for t in rank_ticks), "merged allocator maximum mismatch")
        check(merged_tick["archive_payload_bytes_all_ranks"] == sum(t["archive_payload_bytes"] for t in rank_ticks),
              "rank archive byte sum mismatch")


def windows(n, prefix, width):
    result = {"closed_session": (1, n, "wall_ms"), "first_tick": (1, 1, "tick_ms"),
              "final_tick_including_close": (n, n, "tick_ms")}
    if n >= 2:
        result["last_open_tick"] = (n - 1, n - 1, "tick_ms")
    for end in prefix:
        if 0 < end < n:
            result[f"open_prefix_{end}"] = (1, end, "wall_ms")
    if n >= 2:
        w = min(width, (n - 1) // 2)
        if w:
            result[f"beginning_{w}_ticks"] = (1, w, "wall_ms")
            result[f"late_{w}_ticks_before_close"] = (n - w, n - 1, "wall_ms")
            result[f"late_{w}_tick_p50_before_close"] = (n - w, n - 1, "chunk_p50_ms")
    return result


def window_fields(row, start, end, method):
    lo = start - 1
    ranks = row["ranks"]
    if method == "tick_ms":
        wall = max(r["ticks"][lo]["latency_ms"] for r in ranks)
    elif method == "chunk_p50_ms":
        wall = median(max(rank["ticks"][i]["latency_ms"] for rank in ranks) for i in range(lo, end))
    else:
        # Subtract on each rank before taking the maximum; clocks have different rank-local origins.
        wall = max(r["ticks"][end-1]["cumulative_ms"] - (r["ticks"][lo-1]["cumulative_ms"] if lo else 0)
                   for r in ranks)
    ticks = ranks[0]["ticks"]
    frames = ticks[end-1]["frame_start"] + ticks[end-1]["num_frames"] - ticks[lo]["frame_start"]
    return wall, frames


def failure_summary(doc, extra=None):
    problem = extra or doc.get("failure")
    if not problem:
        return None
    label = (str(problem.get("type", "")) + " " + str(problem.get("message", ""))).lower()
    out_of_memory = any(s in label for s in ("outofmemory", "out of memory", "cuda_error_out_of_memory"))
    if not out_of_memory:
        out_of_memory = any(s in label for s in ("insufficient kv", "insufficient cache", "insufficient blocks",
                                                  "not enough memory", "cannot fit", "exceeds archive byte"))
    where = {**(doc.get("current") or {}), **problem}
    return {**{k: where.get(k) for k in ("phase", "seed", "repeat", "order", "policy", "stage", "rank")},
            "status": "capacity_limit_no_ratio" if out_of_memory else "failed_no_ratio",
            "error_type": problem.get("type"), "failure_utc_ns": problem.get("utc_ns")}


def collect_phase(doc, phase, cfg, gpus, finished):
    measured = {}
    policies = cfg["policies"]
    warmup = phase == "warmups"
    expected = [(seed, repeat, order, policies[(cfg["order_offset"] + repeat + si + order) % len(policies)])
                for repeat in range(cfg["warmups_per_policy"] if warmup else cfg["repeats_per_seed"])
                for si, seed in enumerate(cfg["seeds"][:1] if warmup else cfg["seeds"])
                for order in range(len(policies))]
    rows = doc[phase]
    check(len(rows) <= len(expected) and (not finished or len(rows) == len(expected)), f"unexpected {phase} count")
    n = cfg["warmup_ticks"] if warmup else cfg["ticks"]
    for row, (seed, repeat, order, policy) in zip(rows, expected):
        check((row["phase"], row["seed"], row["repeat"], row["order"], row["policy"]) ==
              (phase, seed, repeat, order, policy), f"incorrect {phase} schedule or duplicate cell")
        check_row(row, cfg, gpus, n)
        measured[seed, repeat, policy] = row
    return measured


def summarize_file(path, prefix, width, doc=None):
    if doc is None:
        doc = read_json(path)
    cfg, gpus, signature = workload(doc)
    n, policies = cfg["ticks"], cfg["policies"]
    is_complete = doc["complete"]
    check(type(is_complete) is bool, "invalid completion flag")
    check(not is_complete or (doc.get("current") is None and doc["ended_utc_ns"] > doc["started_utc_ns"]),
          "completed job has an active cell or missing start/end receipts")
    errors = []
    if not is_complete:
        # A worker may fail first on rank 1, leaving rank 0 with only an NCCL peer-disconnect error.
        journal = path.with_name(path.name.removesuffix(".gz").removesuffix(".partial") + ".journal")
        for failure_path in sorted(journal.glob("failure-rank-*.json")):
            entry = failure_summary(doc, read_json(failure_path))
            if entry not in errors:
                errors.append(entry)
    root_failure = failure_summary(doc)
    if root_failure and root_failure not in errors:
        errors.append(root_failure)
    check(not (errors and is_complete), "complete file has a failure")
    schedule = [(seed, repeat, policy) for repeat in range(cfg["repeats_per_seed"])
                for seed in cfg["seeds"] for policy in policies]
    planned = set(schedule)
    rows = collect_phase(doc, "runs", cfg, gpus, is_complete)
    warmed = collect_phase(doc, "warmups", cfg, gpus, is_complete or bool(rows))
    intervals = [(r["started_utc_ns"], r["ended_utc_ns"]) for r in list(warmed.values()) + list(rows.values())]
    check(all(a[1] <= b[0] for a,b in zip(intervals,intervals[1:])), "timed policies overlap on a pair")
    measurements = {}
    for label, (first, last, method) in windows(n, prefix, width).items():
        vals = {k: window_fields(row, first, last, method) for k, row in rows.items()}
        pairs = {}
        for candidate in CANDIDATES:
            for base in BASES:
                comparisons, ids = [], []
                for seed in cfg["seeds"]:
                    for repeat in range(cfg["repeats_per_seed"]):
                        c = vals.get((seed, repeat, candidate))
                        b = vals.get((seed, repeat, base))
                        if c is None or b is None:
                            continue
                        check(c[1] == b[1], "paired windows emitted different actual frame counts")
                        comparisons.append((b[0], c[0]))
                        ids.append([seed, repeat, b[0] / c[0]])
                name = f"{candidate}_vs_{base}"
                if comparisons:
                    pairs[name] = {**evaluate_ratio(comparisons), "ratios_by_seed_repeat": ids}
                else:
                    failed_policies = {e["policy"] for e in errors if e["status"] == "capacity_limit_no_ratio"}
                    status = "capacity_limit_no_ratio" if {base, candidate} & failed_policies else "no_matched_completed_cells"
                    pairs[name] = {"n": 0, "status": status}
        counts = sorted({v[1] for v in vals.values()})
        measurements[label] = {"ticks_inclusive": [first, last], "method": method, "closed": last == n,
                               "observed_output_frame_counts": counts, "pairs": pairs}
    absent = sorted(planned - rows.keys())
    pair_label = cfg.get("pair_label")
    uuid_present = all(g.get("uuid") for g in gpus)
    output = {"input": path.name, "sp_size": cfg["sp_size"], "complete": is_complete, "steps": cfg["steps"], "ticks": n,
              "height": cfg["height"], "width": cfg["width"], "frames_per_tick": cfg["frames_per_tick"],
              "closed_frames": n * cfg["frames_per_tick"], "seed_order": cfg["seeds"],
              "planned_policies": policies, "pair_label": pair_label, "gpu_models": [g["name"] for g in gpus],
              "concurrency_label": cfg.get("concurrency_label"), "configuration_sha256": signature,
              "uuid_check": "distinct" if uuid_present else "hardware identifiers redacted or unavailable",
              "verified_closed_measurements": len(rows), "verified_closed_warmups": len(warmed),
              "excluded_failures": errors, "missing_cells": absent, "windows": measurements}
    return output


def check_devices(doc, identities):
    gpus = doc["environment"]["gpus"]
    label = doc["configuration"].get("pair_label")
    if not label or not all(d.get("uuid") for d in gpus):
        return
    ids = tuple(d["uuid"] for d in gpus)
    if label in identities:
        check(ids == identities[label], "same pair label refers to different physical rank assignments")
    else:
        check(not any(set(ids) & set(pair) for pair in identities.values()),
              "different GPU pair labels refer to overlapping physical devices")
        identities[label] = ids


def pooled(experiments):
    groups = defaultdict(list)
    for exp in experiments:
        groups[exp["configuration_sha256"]].append(exp)
    result = []
    for signature, group in groups.items():
        exemplar = group[0]
        windows = {}
        for window in exemplar["windows"]:
            combined = {}
            for candidate in CANDIDATES:
                for base in BASES:
                    name = f"{candidate}_vs_{base}"
                    matched = {}
                    for exp in group:
                        pair_key = exp["pair_label"] or exp["input"]
                        entry = exp["windows"][window]["pairs"][name]
                        for seed, repeat, value in entry.get("ratios_by_seed_repeat", []):
                            key = pair_key, seed, repeat
                            check(key not in matched, f"duplicate physical-pair/seed/repeat cell in {window} / {name}; exclude retry duplicates")
                            matched[key] = value
                    if matched:
                        vals = list(matched.values())
                        combined[name] = {**spread(vals), "wins": sum(x > 1 for x in vals),
                                          "ties": sum(x == 1 for x in vals), "losses": sum(x < 1 for x in vals),
                                          "median_by_seed": {str(s): median(v for (_, seed, _), v in matched.items() if seed == s)
                                                             for s in sorted({seed for _, seed, _ in matched})},
                                          "distinct_seeds": len({seed for _, seed, _ in matched}),
                                          "physical_pair_labels": sorted({k[0] for k in matched})}
                    else:
                        failed = {err["policy"] for exp in group for err in exp["excluded_failures"]
                                  if err["status"] == "capacity_limit_no_ratio"}
                        combined[name] = {"n": 0, "status": ("capacity_limit_no_ratio" if {base, candidate} & failed
                                                            else "no_matched_completed_cells")}
            windows[window] = combined
        result.append({"configuration_sha256": signature,
                       **{k: exemplar[k] for k in ("sp_size", "steps", "ticks", "width", "height", "frames_per_tick",
                                                   "closed_frames", "concurrency_label", "gpu_models")},
                       "input_files": [e["input"] for e in group], "windows": windows})
    return result


def verify(args):
    report, identities = [], {}
    for path in args.results:
        try:
            doc = read_json(path)
            check_devices(doc, identities)
            report.append(summarize_file(path, args.prefix, args.window, doc))
        except (ValueError, KeyError, OSError, TypeError) as error:
            raise ValueError(f"{path.name}: {error}") from error
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--prefix", type=int, nargs="+", default=[6, 12, 18, 24, 30, 36, 48, 60],
                        help="Completed open tick counts of interest")
    parser.add_argument("--window", type=int, default=6, help="Width of beginning and late windows in ticks")
    args = parser.parse_args()
    check(args.window > 0 and min(args.prefix) > 0, "window and prefixes must be positive")
    report = verify(args)
    print(json.dumps({"schema_version": 1, "definitions": {
        "ratio": "Within same SP4 source file and four-device group, seed, repeat, resolution, steps and configured total ticks: baseline wall / candidate wall; >1 favors candidate.",
        "closed_session": "Rank-max wall from start through the synchronized final tick and decoder tail; independent fresh sessions.",
        "open_prefix": "Unclosed prefix of a longer measured session; actual emitted frames exclude the held-back decoder tail. Prefixes from the same stream are correlated.",
        "late": "Last equally sized window before the final close; excludes final decoder flush. Windows use max of within-rank cumulative deltas. The separate chunk p50 uses the median of rank-max synchronized tick-call times.",
        "oom": "Capacity failures produce no latency ratio for the failed policy, including partially generated prefixes.",
        "concurrency": "Only within-file SP4 comparisons are computed; SP2 and SP4 trials never form a ratio. Concurrency labels describe the prescribed environment; external samples are required for observed process contention."},
        "experiments": report, "pooled_within_pair_ratios": pooled(report)}, indent=2, allow_nan=False))
    

if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as error:
        sys.exit(f"Verification failed: {error}")
