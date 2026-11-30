"""Independently check both completed C2 W6 SP2 benchmark JSONs. Uses only the standard library."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median


POLICIES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
BASELINES = POLICIES[:2]
SEEDS = (42, 123, 2026)
GIB = 1024**3
COMMIT = "b7f1c494454eefbb6168e4de3a9417067bef25bb"
SOURCE_HASH = "1b612c3d7319fe891759a269a2c22c5001e57c8ad132bf727e9e02d652375f81"
BENCH_HASH = "c4f4e874ee8b70d4d9bb95db38fb2720cff90ef5e91d703ef760f5bbb9b731b1"
SNAPSHOT = "a1ae04d11ae4ea176d1f76de634c115944f9882d"
# Canonical JSON fingerprints of the public W6 shard SHA-256 map and six prompt/camera pairs.
WEIGHTS_HASH = "514b9e3519d52d209ee56d08657e35cdd44f67987f706744a619c084202fc60f"
BRIDGE_HASH = "22b415b4e162e11a7cfbc7593cb0b9bfa33fa0cbbc0fe28fa937f901e21fa310"
MEMORY = ("start_allocated_bytes", "start_reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes")
TICK_COUNTERS = ("frame_start", "num_frames", "withheld_frames", "history_tokens", "archive_latent_frames")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def count(value, label):
    require(type(value) is int and value >= 0, f"{label} must be a nonnegative integer")
    return value


def timing(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"Invalid {label}: {value}")
    return value


def compare(actual, expected, label):
    if type(expected) is int:
        require(type(actual) is int and actual == expected, f"{label}: expected {expected}, got {actual}")
    else:
        require(type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-6),
                f"{label}: expected {expected}, got {actual}")


def spread(values):
    return {"n": len(values), "min": min(values), "median": median(values), "max": max(values)}


def check_spread(recorded, values, name):
    for field, value in spread(values).items():
        compare(recorded[field], value, f"{name}.{field}")


def check_environment(data, steps):
    require(data["complete"] is True and data["schema_version"] == 1, "Expected completed benchmark schema v1")
    cfg, env = data["configuration"], data["environment"]
    expected = dict(steps=steps, seeds=list(SEEDS), policies=list(POLICIES), warmups_per_policy=1,
                    repeats_per_seed=5, profile_repeats_per_seed=1, height=384, width=640,
                    frames_per_tick=49, history_budget=18, dtype="bfloat16", sp_size=2, guidance_scale=1)
    for key, value in expected.items():
        require(cfg[key] == value, f"Unexpected configuration.{key}: {cfg[key]}")
    require(fingerprint(cfg["bridge"]) == BRIDGE_HASH, "Prompt or camera sequence differs from W6")
    model = cfg["model"]
    require(model["snapshot_from_manifest"] == SNAPSHOT and fingerprint(model["sha256"]) == WEIGHTS_HASH,
            "W6 model snapshot or weight shard hashes differ")
    require(env["verified_source_manifest"] == {"commit": COMMIT, "files_checked": 2567,
                                                "manifest_sha256": SOURCE_HASH}, "Source verification receipt differs")
    require(env["benchmark_sha256"] == BENCH_HASH, "Benchmark script SHA-256 differs")
    gpus = env["gpus"]
    require(len(gpus) == 2 and [g["rank"] for g in gpus] == [0, 1], "Expected GPU inventory for ranks 0 and 1")
    for gpu in gpus:
        require(gpu["name"] and count(gpu["memory_bytes"], "GPU memory") > 0, "Incomplete GPU device properties")
    uuids = [g["uuid"] for g in gpus]
    warnings = []
    if all(uuids):
        require(len(set(uuids)) == 2, "Both workers report the same GPU UUID")
    else:
        warnings.append("Device UUID incomplete in PyTorch metadata; check GPU identity in the external job inventory.")
    if env.get("git_head") not in (None, COMMIT) or env.get("tracked_worktree_changes"):
        warnings.append("Runtime source manifest matched; checkout metadata reports a different HEAD or tracked edits.")
    signature = {key: env[key] for key in ("gpus", "pytorch", "cuda", "vllm", "driver", "omp_num_threads", "python",
                                          "platform", "benchmark_sha256", "verified_source_manifest")}
    return signature, warnings


def check_rank(rank, gpu, archived, profile):
    require(rank["rank"] == gpu["rank"] and len(rank["ticks"]) == 6, "Unexpected rank identity or tick count")
    latency = timing(rank["latency_ms"], "rank latency")
    mem = rank["gpu_memory"]
    for key in MEMORY:
        count(mem[key], key)
    require(0 < mem["start_allocated_bytes"] <= mem["peak_allocated_bytes"] <= mem["peak_reserved_bytes"]
            and mem["start_allocated_bytes"] <= mem["start_reserved_bytes"] <= mem["peak_reserved_bytes"],
            "Invalid allocator peak/start counters")
    require(mem["peak_reserved_bytes"] <= gpu["memory_bytes"], "Allocator peak exceeds device capacity")
    cleanup = rank["cleanup"]
    require(count(cleanup["free_blocks_before"], "initial free blocks") == cleanup["free_blocks_after"]
            and all(cleanup[key] == 0 for key in ("runner_sessions", "pipeline_sessions", "archive_bytes_after_close")),
            "Session, KV pages or CPU archive remained after close")
    emitted, last_payload, host_total = 0, 0, 0.0
    for idx, tick in enumerate(rank["ticks"]):
        for key in TICK_COUNTERS:
            count(tick[key], key)
        require(tick["frame_start"] == emitted, f"Frame discontinuity at tick {idx}")
        emitted += tick["num_frames"]
        require(tick["archive_latent_frames"] == (13 * (idx + 1) if archived else 0),
                f"Unexpected archived frame count at tick {idx}")
        payload = count(tick["archive_payload_bytes"], "archive bytes")
        require((payload > last_payload if archived else payload == 0), f"Unexpected archive growth at tick {idx}")
        last_payload = payload
        host = timing(tick["host_execute_ms"], "tick host time")
        stage = tick["stage_replacement_ms"]
        if profile and archived:
            require(timing(stage, "stage time") <= host + 0.01, "Staging exceeded enclosing execute_model wall time")
        else:
            require(stage is None, "Stage timing found outside an archived profiling pass")
        host_total += host
    require(emitted == 294 and rank["ticks"][-1]["withheld_frames"] == 0, "Unfinished 294-frame rollout")
    require(host_total <= latency + 0.01, "Sum of native tick calls exceeded enclosing rank wall time")


def check_run(row, gpus, profile):
    archived = row["policy"] not in BASELINES
    ranks = row["ranks"]
    require(len(ranks) == 2 and len(row["ticks"]) == 6, "Incomplete two-rank rollout")
    for rank, gpu in zip(ranks, gpus):
        check_rank(rank, gpu, archived, profile)
    latency = max(r["latency_ms"] for r in ranks)
    compare(row["latency_ms"], latency, "max-rank latency")
    require(row["cleanup"] == [r["cleanup"] for r in ranks], "Rank cleanup summaries differ")
    peaks = {key: max(r["gpu_memory"][key] for r in ranks) for key in MEMORY}
    for key, value in peaks.items():
        compare(row["gpu_memory"][key], value, key)
    payloads, stage_ms = [], []
    for idx, merged in enumerate(row["ticks"]):
        ticks = [r["ticks"][idx] for r in ranks]
        for key in TICK_COUNTERS:
            require(merged[key] == ticks[0][key] == ticks[1][key], f"Tick {idx} disagrees across ranks on {key}")
        compare(merged["max_rank_host_execute_ms"], max(t["host_execute_ms"] for t in ticks), "tick wall time")
        payload = sum(t["archive_payload_bytes"] for t in ticks)
        compare(merged["archive_payload_bytes_all_ranks"], payload, "two-rank tick payload")
        payloads.append(payload)
        if archived and profile:
            stage = max(t["stage_replacement_ms"] for t in ticks)
            compare(merged["stage_replacement_ms"], stage, "max-rank tick stage time")
            stage_ms.append(stage)
        else:
            require(merged["stage_replacement_ms"] is None, "Unexpected merged stage timing")
    peak_payload = max(payloads)
    compare(row["cpu_archive"]["peak_committed_bytes_all_ranks"], peak_payload, "two-rank archive peak")
    if profile:
        compare(row["stage_replacement_calls_per_rank"], len(stage_ms), "profiled calls per rank")
        compare(row["stage_replacement_ms"], float(sum(stage_ms)), "profiled time across six ticks")
    else:
        require("stage_replacement_calls_per_rank" not in row and "stage_replacement_ms" not in row,
                "Formal measurement has profile counters")
    return {"latency_ms": latency, "peak_allocated_bytes": peaks["peak_allocated_bytes"],
            "peak_reserved_bytes": peaks["peak_reserved_bytes"],
            "peak_committed_archive_bytes_all_ranks": peak_payload, "profiled_stage_replacement_ms": sum(stage_ms)}


def collect(rows, gpus, profile):
    measured = {}
    repeats = 1 if profile else 5
    require(len(rows) == repeats * len(SEEDS) * len(POLICIES), "Unexpected number of benchmark rows")
    for index, row in enumerate(rows):
        block, order = divmod(index, len(POLICIES))
        repeat, seed_index = divmod(block, len(SEEDS))
        policy = POLICIES[(repeat + seed_index + order) % len(POLICIES)]
        key = (SEEDS[seed_index], repeat, policy)
        require((row["seed"], row["repeat"], row["policy"], row["order"]) == (*key, order),
                f"Missing, duplicate or incorrectly ordered measurement at row {index}")
        try:
            measured[key] = check_run(row, gpus, profile)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{'profile' if profile else 'timed'} {key}: {exc}") from exc
    return measured


def summarize(data, measured, profiles):
    result = {}
    for policy in POLICIES:
        keys = [k for k in measured if k[2] == policy]
        stats = {}
        for metric, unit, divisor in (("latency_ms", "latency_s", 1000), ("peak_allocated_bytes", "peak_allocated_gib", GIB),
                                     ("peak_reserved_bytes", "peak_reserved_gib", GIB),
                                     ("peak_committed_archive_bytes_all_ranks", "two_rank_archive_gib", GIB)):
            values = [measured[k][metric] for k in keys]
            check_spread(data["summaries"][policy][metric], values, f"{policy}.{metric}")
            stats[unit] = spread([v / divisor for v in values])
        stage = [entry["profiled_stage_replacement_ms"] for k, entry in profiles.items() if k[2] == policy]
        check_spread(data["summaries"][policy]["profiled_stage_replacement_ms"], stage, f"{policy}.profiled_stage_ms")
        stats["profiled_stage_ms"] = spread(stage)
        stats["latency_median_s_by_seed"] = {str(seed): median(measured[k]["latency_ms"] for k in keys if k[0] == seed)
                                             / 1000 for seed in SEEDS}
        stats["paired_ratios"] = {}
        for base in BASELINES:
            ratios = {k[:2]: measured[k[:2] + (base,)]["latency_ms"] / measured[k]["latency_ms"] for k in keys}
            values = list(ratios.values())
            check_spread(data["paired_ratios"][policy][base], values, f"{policy} vs {base}")
            wins = sum(v > 1 for v in values)
            ties = values.count(1)
            stats["paired_ratios"][base] = {**spread(values), "wins": wins, "ties": ties,
                                            "losses": len(values) - wins - ties,
                                            "median_by_seed": {str(s): median(v for k, v in ratios.items() if k[0] == s)
                                                               for s in SEEDS}}
        result[policy] = stats
    return result


def check_file(path, steps):
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
        environment, warnings = check_environment(data, steps)
        measured = collect(data["runs"], environment["gpus"], False)
        profiles = collect(data["profile_runs"], environment["gpus"], True)
        results = summarize(data, measured, profiles)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return environment, warnings, {"sha256": hashlib.sha256(raw).hexdigest(), "timed_runs": len(measured),
                                   "profile_runs": len(profiles), "policies": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("four_step", type=Path)
    ap.add_argument("eight_step", type=Path)
    args = ap.parse_args()
    env4, warnings4, four = check_file(args.four_step, 4)
    env8, warnings8, eight = check_file(args.eight_step, 8)
    require(env4 == env8, "Hardware or software changed across step counts: " +
            ", ".join(key for key in env4 if env4[key] != env8[key]))
    output = {"commit": COMMIT, "model_snapshot": SNAPSHOT, "environment": env4,
              "warnings": sorted(set(warnings4 + warnings8)), "steps": {"4": four, "8": eight}}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        sys.exit(1)
