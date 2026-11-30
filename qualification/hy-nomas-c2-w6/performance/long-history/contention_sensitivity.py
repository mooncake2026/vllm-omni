"""Compare within-job timing pairs after filtering by sampled device contention."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


BASELINES = ("full", "recent")
CANDIDATES = ("uniform", "recent_mix_uniform", "temporal_context")
FILTERS = ("all", "screened", "no_guardian", "solo_at_all_snapshots")
METRICS = ("closed_session", "late_before_close")
CONFIG_KEYS = ("sp_size", "height", "width", "ticks", "steps", "frames_per_tick", "history_budget",
               "chunk_latent_frames", "max_chunk_latent_frames", "archive_gib_per_rank")


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def flags(cell):
    n, full, solo = (cell[key] for key in ("snapshots", "all_target_devices_sampled",
                                          "one_benchmark_alone_on_each_target"))
    other, multi, guardian = (cell[key] for key in ("other_or_unidentified_on_target",
                                                      "multiple_benchmarks_on_a_target", "guardian_on_target"))
    if not (0 <= solo <= full <= n and all(0 <= x <= n for x in (other, multi, guardian))):
        raise ValueError("Invalid device count in a formal cell")
    screened = full > 0 and other == multi == 0
    no_guardian = screened and guardian == 0
    return True, screened, no_guardian, no_guardian and solo == n


def durations(row, config, width):
    n = config["ticks"]
    if row["phase"] != "runs" or row["n_ticks"] != n or len(row["ranks"]) != config["sp_size"]:
        raise ValueError("Unexpected rollout phase, length or rank count")
    ranks = row["ranks"]
    w = min(width, (n - 1) // 2)
    if not w:
        raise ValueError("At least three ticks are needed for equal-width open windows")
    closed, tail = [], []
    for rank in ranks:
        ticks = rank["ticks"]
        if len(ticks) != n or not ticks[-1]["close"] or any(t["close"] for t in ticks[:-1]):
            raise ValueError("Unexpected close position")
        closed.append(rank["wall_ms"])
        tail.append(ticks[n-2]["cumulative_ms"] - ticks[n-w-2]["cumulative_ms"])
    result = max(closed), max(tail)
    if any(not math.isfinite(v) or v <= 0 for v in (*closed, *tail)):
        raise ValueError("Missing positive finite timings")
    if not math.isclose(row["wall_ms"], result[0], rel_tol=1e-9):
        raise ValueError("Rank-max wall time mismatch")
    return result


def preferred(ratios):
    if not ratios:
        return None
    value = median(ratios)
    return "candidate" if value > 1 else "baseline" if value < 1 else "tie"


def ratio_stats(ratios):
    if not ratios:
        return [0, None, None, None, 0]
    return [len(ratios), round(median(ratios), 6), round(min(ratios), 6), round(max(ratios), 6),
            sum(r > 1 for r in ratios)]


def match_jobs(observations, paths, width):
    by_key = {}
    columns = observations["method"]["formal_cell_columns"]
    for job in observations["jobs"]:
        key = (job["assignment"], job["ticks"], job["steps"], tuple(job["seeds"]), tuple(job["policies"]),
               tuple(tuple(cell[:3]) for cell in job["formal_cells"]))
        if key in by_key:
            raise ValueError("Ambiguous device receipt; provide a separate observation report for each retry")
        by_key[key] = job
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        doc = read_json(path)
        cfg = doc["configuration"]
        rollouts = doc["runs"]
        identities = [(r["seed"], r["repeat"], r["policy"]) for r in rollouts]
        key = (cfg["pair_label"], cfg["ticks"], cfg["steps"], tuple(cfg["seeds"]), tuple(cfg["policies"]), tuple(identities))
        if key not in by_key or key in seen:
            raise ValueError("Missing or duplicated device receipt")
        seen.add(key)
        receipt = by_key[key]
        if cfg["pair_label"] not in ("pairA", "pairB", "pairC", "quadAB") or doc["kind"] != "hy_nomas_long_history":
            raise ValueError("Unexpected benchmark assignment or kind")
        if len(identities) != len(set(identities)) or receipt["complete"] != doc["complete"]:
            raise ValueError("Inconsistent or repeated rollout receipts")
        # Capacity probes have no prewarmed timing blocks. Their group may still contain paired measured jobs.
        if not rollouts or not cfg["warmups_per_policy"]:
            continue
        blocks = defaultdict(dict)
        for row, values in zip(rollouts, receipt["formal_cells"]):
            if len(values) != len(columns) or row["policy"] not in (*BASELINES, *CANDIDATES):
                raise ValueError("Unexpected formal cell schema or policy")
            policy = row["policy"]
            block = blocks[row["seed"], row["repeat"]]
            block[policy] = (durations(row, cfg, width), flags(dict(zip(columns, values))))
        group_key = tuple(cfg[k] for k in CONFIG_KEYS)
        groups[group_key].extend((cfg["pair_label"], block) for block in blocks.values())
    return groups


def summarize(blocks):
    comparisons, rankings = {}, {}
    for metric, name in enumerate(METRICS):
        comparison = {}
        ranking = {}
        for baseline in BASELINES:
            all_candidate_ratios = {f: {c: [] for c in CANDIDATES} for f in FILTERS}
            for candidate in CANDIDATES:
                paired = {f: [] for f in FILTERS}
                for block in blocks:
                    if baseline not in block or candidate not in block:
                        continue
                    base, cand = block[baseline], block[candidate]
                    ratio = base[0][metric] / cand[0][metric]
                    for index, profile in enumerate(FILTERS):
                        if base[1][index] and cand[1][index]:
                            paired[profile].append(ratio)
                            if all(c in block and block[c][1][index] for c in CANDIDATES):
                                all_candidate_ratios[profile][candidate].append(ratio)
                original = preferred(paired["all"])
                changed = [f for f in FILTERS[1:] if paired[f] and preferred(paired[f]) != original]
                comparison[f"{candidate}_vs_{baseline}"] = {
                    "profiles": [ratio_stats(paired[f]) for f in FILTERS],
                    "median_preference_changed_from_all": changed,
                }
            # Rank all three candidates only on blocks containing every candidate and this baseline.
            leaders = []
            for profile in FILTERS:
                by_candidate = all_candidate_ratios[profile]
                n = len(by_candidate[CANDIDATES[0]])
                if n:
                    scores = {c: median(values) for c, values in by_candidate.items()}
                    best = max(scores.values())
                    leaders.append([n, sorted(c for c, score in scores.items() if score == best)])
                else:
                    leaders.append([0, []])
            ranking[baseline] = {"profiles": leaders,
                                 "leader_changed_from_all": [FILTERS[i] for i in range(1, len(leaders))
                                                             if leaders[i][0] and leaders[i][1] != leaders[0][1]]}
        comparisons[name] = comparison
        rankings[name] = ranking
    return {"comparisons": comparisons, "candidate_leader_on_common_blocks": rankings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True, help="device_checks.py output")
    parser.add_argument("--window", type=int, default=6, help="requested width of the open late window")
    parser.add_argument("--output", type=Path, help="compact JSON destination (default stdout)")
    parser.add_argument("jobs", type=Path, nargs="+", help="validated benchmark .json[.gz] or .json.partial[.gz] receipts")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("window must be positive")
    groups = match_jobs(read_json(args.observations), args.jobs, args.window)
    reports = []
    for key, assigned in sorted(groups.items()):
        config = dict(zip(CONFIG_KEYS, key))
        n = config["ticks"]
        w = min(args.window, (n - 1) // 2)
        assignments = sorted(set(group for group, _ in assigned))
        subsets = {"all_assignments": [block for _, block in assigned]}
        if "pairB" in assignments:
            subsets["pairB_only"] = [block for group, block in assigned if group == "pairB"]
        reports.append({"config": config, "assignments": assignments,
                        "late_tick_range_inclusive": [n - w, n - 1],
                        "strata": {name: summarize(blocks) for name, blocks in subsets.items()}})
    report = {"schema_version": 1, "profiles_in_order": FILTERS,
              "ratio_columns": ["n_pairs", "median_baseline_over_candidate", "min", "max", "candidate_faster_count"],
              "leader_columns": ["n_common_blocks", "candidates_with_largest_median_ratio"],
              "method": {
                  "pairing": "Within a measured job, seed and repeat. Both policy rollouts must satisfy the same profile. Completed rollouts from prewarmed jobs are eligible. SP size, resolution, length, budget and steps stay separate.",
                  "screened": "Both rollouts have at least one complete target-device snapshot and zero sightings of other/unidentified processes or multiple benchmarks on any target. Guardians are allowed.",
                  "no_guardian": "Screened with zero guardian sightings on any target in either rollout.",
                  "solo_at_all_snapshots": "Every sampled snapshot in both rollouts covers every target and shows exactly one benchmark and no additional listed process on each. This filter cannot resolve activity between samples.",
                  "window": "Closed session is the maximum rank wall time. The open late window ends one tick before close and uses the maximum within-rank cumulative time difference. Width is min(requested width, floor((ticks-1)/2)). Filtering uses the whole rollout even for late-window ratios.",
                  "interpretation": "Ratios above one favor the candidate. Nonempty comparisons flag changes in the direction of the unrounded median. Candidate leaders are descriptive and require every candidate and baseline on identical blocks. Empty profiles support no comparison. Sparse sampling, unequal selection and residual contention preclude a causal estimate.",
              }, "experiments": reports}
    encoded = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
