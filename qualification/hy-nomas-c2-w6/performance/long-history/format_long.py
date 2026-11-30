# SPDX-License-Identifier: Apache-2.0
"""Render compact Markdown from redacted long-history records and their matching verifier JSON."""
import argparse
from collections import defaultdict
import gzip
import importlib.util
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.dont_write_bytecode = True
GIB = 1024**3
ROOT = Path(__file__).resolve().parent
POLICIES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
LATE = re.compile(r"late_(\d+)_ticks_before_close")
PREFIX = re.compile(r"open_prefix_(\d+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_verifier(size):
    require(size in (2, 4), f"Unsupported SP size {size}")
    directory = ROOT if size == 2 else ROOT / "sp4"
    spec = importlib.util.spec_from_file_location(f"verify_sp{size}", directory / "verify_long.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(summaries, paths):
    files = {p.name: p for p in paths}
    require(len(files) == len(paths), "Input record basenames must be unique")
    seen, groups, failures = set(), {}, set()
    for path in summaries:
        published = load_json(path)
        require(published["schema_version"] == 1 and published["experiments"], f"Invalid summary {path.name}")
        verified, verifier, sp = [], None, None
        for exp in published["experiments"]:
            name = exp["input"]
            require(name in files and name not in seen, f"Missing or repeated source record: {name}")
            seen.add(name)
            doc = load_json(files[name])
            cfg = doc["configuration"]
            require(not any(g.get("uuid") for g in doc["environment"]["gpus"]), f"Expected redacted record {name}")
            if sp is None:
                sp = cfg["sp_size"]
                verifier = load_verifier(sp)
            require(cfg["sp_size"] == sp, "Each verifier summary must cover one SP degree")
            labels = exp["windows"]
            prefix = [int(m[1]) for key in labels if (m := PREFIX.fullmatch(key))]
            widths = [int(m[1]) for key in labels if (m := LATE.fullmatch(key))]
            require(len(widths) <= 1, "Ambiguous verification window width")
            width = widths[0] if widths else 1
            fresh = verifier.summarize_file(files[name], prefix, width, doc)
            require(json.loads(json.dumps(fresh)) == exp,
                    f"Verifier result differs for {name}; use records and summary from the same run")
            verified.append(fresh)
            key = exp["configuration_sha256"]
            group = groups.setdefault(key, {"cfg": cfg, "rows": defaultdict(list), "pairs": defaultdict(dict),
                                            "window": None, "planned": set(), "cells": set(), "ids": set()})
            group["planned"].update(cfg["policies"])
            hardware = cfg["pair_label"] or name
            for failure in exp["excluded_failures"]:
                if failure["policy"] and failure["status"] in ("capacity_limit_no_ratio", "failed_no_ratio"):
                    failures.add((sp, cfg["steps"], cfg["ticks"], cfg["width"], cfg["height"], cfg["frames_per_tick"],
                                  failure["policy"], failure["status"]))
            if not doc["runs"] or cfg["warmups_per_policy"] == 0:
                continue
            late = None
            if widths:
                bounds = tuple(labels[f"late_{width}_ticks_before_close"]["ticks_inclusive"])
                require(bounds[1] < cfg["ticks"], "Late window unexpectedly includes the close")
                require(group["window"] in (None, bounds), "Different late windows in one configuration")
                group["window"] = bounds
                late = bounds
            local = {}
            for row in doc["runs"]:
                unit = row["seed"], row["repeat"]
                identity = hardware, *unit, row["policy"]
                require(identity not in group["cells"], f"Duplicate completed run {identity} in configuration")
                group["cells"].add(identity)
                ranks = row["ranks"]
                wall, frames = verifier.window_fields(row, 1, cfg["ticks"], "wall_ms")
                require(frames == exp["closed_frames"], "Observed frame total differs from verified closed length")
                gpu = max(t["peak_allocated_bytes"] for r in ranks for t in r["ticks"])
                cpu = max(sum(r["ticks"][i]["archive_payload_bytes"] for r in ranks) for i in range(cfg["ticks"]))
                tail = verifier.window_fields(row, *late, "wall_ms")[0] if late else None
                record = dict(wall=wall, gpu=gpu, cpu=cpu, frames=frames, tail=tail)
                group["rows"][row["policy"]].append(record)
                group["ids"].add(unit)
                local[(*unit, row["policy"])] = record
            # All timing comparisons are formed inside one source file; runs on other devices never form pairs.
            for (seed, rep, pol), record in local.items():
                for base in POLICIES[:2]:
                    other = local.get((seed, rep, base))
                    if pol == base or other is None:
                        continue
                    for metric, win in (("wall", "closed_session"), ("tail", f"late_{width}_ticks_before_close")):
                        if record[metric] is None:
                            continue
                        ratio = other[metric] / record[metric]
                        if pol in POLICIES[2:]:
                            verified_ratios = labels[win]["pairs"][f"{pol}_vs_{base}"]["ratios_by_seed_repeat"]
                            expected = [r for s, j, r in verified_ratios if (s, j) == (seed, rep)]
                            require(expected == [ratio], "Derived baseline ratio disagrees with verifier")
                        group["pairs"][pol, base, metric][hardware, seed, rep] = ratio
        require(verifier.pooled(verified) == published["pooled_within_pair_ratios"],
                f"Recomputed pooled values differ in {path.name}")
    require(seen == set(files), "Some supplied records are absent from the verification summaries")
    return groups, failures


def ratio_cell(group, policy, baseline, metric):
    vals = list(group["pairs"].get((policy, baseline, metric), {}).values())
    if not vals:
        return "—"
    wins = sum(v > 1 for v in vals)
    return f"{median(vals):.3f}× [{min(vals):.3f}–{max(vals):.3f}] {wins}/{len(vals)}"


def render(groups, failures, language):
    zh = language == "zh"
    paragraphs = [
        ("每个加速比均为同一 GPU 组、seed 和重复轮内的基线耗时除以当前策略耗时。表中列出中位数、"
         "最小至最大值及更快的轮数/配对轮数。完整会话包含关流和尾帧输出。末段窗口在关流前结束。"
         "显存列为各轮中所有 rank 的最大 PyTorch 已分配显存峰值的中位数。CPU 列为各轮所有 rank "
         "已提交归档载荷之和的峰值中位数。两者单位均为 GiB。"
         if zh else "Ratios divide baseline time by policy time within the same GPU group, seed and repeat. Each cell "
         "gives the median, [min–max] and faster runs / paired runs. Closed sessions include the decoder flush. "
         "Late windows end before the final tick. GPU memory is the median rollout peak of allocated PyTorch memory "
         "on the highest rank by usage. CPU memory is the median peak of committed archive bytes summed over all ranks, "
         "in GiB for both columns.")
    ]
    sorted_groups = sorted(groups.values(), key=lambda g: (g["cfg"]["sp_size"], g["cfg"]["steps"], g["cfg"]["ticks"],
                              g["cfg"]["width"], g["cfg"]["height"], g["cfg"]["warmups_per_policy"], str(g["cfg"]["concurrency_label"])))
    for group in sorted_groups:
        if not group["rows"]:
            continue
        cfg = group["cfg"]
        n = cfg["ticks"]
        seeds = sorted({s for s, _ in group["ids"]})
        repeats = sorted({sum(s == candidate for s, _ in group["ids"]) for candidate in seeds})
        rep_text = "/".join(map(str, repeats))
        frames = {r["frames"] for rows in group["rows"].values() for r in rows}
        require(len(frames) == 1, "Differing observed frame counts in one table")
        frames = next(iter(frames))
        device = f"SP{cfg['sp_size']} · {cfg['width']}×{cfg['height']}"
        if zh:
            title = f"#### {device} · {cfg['steps']} 步 · {n} 段"
            line = f"每次完整输出 {frames:,} 帧。已测 {len(seeds)} 个 seed，每个 {rep_text} 个重复轮。"
            headers = ["策略", "轮数", "完整耗时中位数（秒）", "完整 · 对 full", "完整 · 对 recent", "末段 · 对 full", "末段 · 对 recent",
                       "GPU GiB", "CPU GiB"]
        else:
            title = f"#### {device} · {cfg['steps']} steps · {n} ticks"
            line = f"Each completed rollout emitted {frames:,} frames. {len(seeds)} seeds, {rep_text} repeats per seed."
            headers = ["Policy", "Runs", "Median closed s", "Closed vs full", "Closed vs recent", "Late vs full",
                       "Late vs recent", "GPU GiB", "CPU GiB"]
        bounds = group["window"]
        if bounds:
            line += (f" 末段窗口取第 {bounds[0]} 至 {bounds[1]} 段。" if zh else
                     f" The late window covers ticks {bounds[0]}–{bounds[1]}.")
        lines = ["| " + " | ".join(headers) + " |", "| --- | " + " | ".join(["---:"] * (len(headers) - 1)) + " |"]
        for pol in POLICIES:
            rows = group["rows"].get(pol)
            if not rows:
                continue
            fields = [f"`{pol}`", str(len(rows)), f"{median(r['wall'] for r in rows) / 1e3:.3f}"]
            fields.extend(ratio_cell(group, pol, base, metric) for metric in ("wall", "tail") for base in POLICIES[:2])
            fields.extend(f"{median(r[key] for r in rows) / GIB:.2f}" for key in ("gpu", "cpu"))
            lines.append("| " + " | ".join(fields) + " |")
        paragraphs.extend([title, line, "\n".join(lines)])
    for sp, steps, ticks, width, height, frames, policy, status in sorted(failures):
        capacity = status == "capacity_limit_no_ratio"
        if zh:
            msg = "触及容量上限" if capacity else "运行失败"
            paragraphs.append(f"SP{sp}、{width}×{height}、{steps} 步、{ticks} 段（每段 {frames} 帧）的 "
                              f"`{policy}` 有一次试跑{msg}，该试跑没有配对耗时。")
        else:
            msg = "encountered a capacity limit" if capacity else "failed"
            paragraphs.append(f"A `{policy}` attempt at SP{sp}, {width}×{height}, {steps} steps and {ticks} ticks "
                              f"({frames} requested frames/tick) {msg}. This attempt contributes no paired latency.")
    return "\n\n".join(paragraphs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, action="append", required=True, help="Public verifier JSON; repeat to combine SP2/SP4")
    p.add_argument("--records", type=Path, nargs="+", required=True, help="Redacted input JSON or JSON.gz files, basenames as verified")
    p.add_argument("--lang", choices=("en", "zh"), default="en")
    a = p.parse_args()
    groups, failures = summarize(a.summary, a.records)
    print(render(groups, failures, a.lang))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        sys.exit(f"Report generation failed: {exc}")
