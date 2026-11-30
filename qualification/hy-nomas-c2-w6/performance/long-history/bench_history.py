# SPDX-License-Identifier: Apache-2.0
"""Measure five native Hy-Nomas history policies on the W6 bridge workload."""

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch


POLICIES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
ARCHIVED = POLICIES[2:]
HEIGHT, WIDTH, FRAMES, BUDGET = 384, 640, 49, 18
BRIDGE = (
    ("From the riverbank a low wooden footbridge crosses a bend. It has red rails and a triangular brace, "
     "beside a pale boulder on the left.", None),
    ("The camera turns away from the river into dense trees.", "pan_right"),
    ("Tree trunks fill the view. Only the forest path is visible.", "forward"),
    ("The lens lingers on ferns inside the forest.", None),
    ("The camera turns back towards the original river crossing.", "pan_left"),
    ("The river crossing stays in view as the camera settles.", None),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Hy-Nomas-Diffusers model directory")
    parser.add_argument("--output", required=True, type=Path, help="New result JSON file on rank 0")
    parser.add_argument("--weights-manifest", type=Path, help="W6 weights.json with snapshot and expected shard hashes")
    parser.add_argument("--source-manifest", type=Path, help="Verify the checkout or exported source against Git blob IDs")
    parser.add_argument("--steps", type=int, choices=(4, 8), default=4, help="Denoising steps per tick (default 4)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--repeats", type=int, default=5, help="Measured blocks per seed (default 5)")
    parser.add_argument("--profile-repeats", type=int, default=1, help="Separate profiled blocks per seed (default 1)")
    parser.add_argument("--warmups", type=int, default=1, help="Warm-up rollouts per policy before measurement (default 1)")
    args = parser.parse_args()
    if min(args.repeats, args.warmups) < 1 or args.profile_repeats < 0:
        parser.error("repeats and warmups must be positive; profile-repeats must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**63 for s in args.seeds):
        parser.error("provide distinct seeds in [0, 2**63)")
    return args


def schedule(seeds, repeats):
    for repeat in range(repeats):
        for offset, seed in enumerate(seeds):
            start = (offset + repeat) % len(POLICIES)
            for order, policy in enumerate(POLICIES[start:] + POLICIES[:start]):
                yield seed, repeat, order, policy


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def identify_model(root, manifest):
    actual = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.safetensors"))}
    if not actual:
        raise ValueError(f"No weight shards under {root}")
    snapshot = None
    if manifest:
        expected = json.loads(manifest.read_text())
        if actual != expected["weights"]:
            raise ValueError("Model shard names or SHA256 hashes differ from the W6 weights manifest")
        snapshot = expected["snapshot"]
    return {"root": str(root.resolve()), "snapshot_from_manifest": snapshot, "sha256": actual}


def make_requests(request, tick_key, seed, steps):
    items = []
    for i, (prompt, camera) in enumerate(BRIDGE):
        item = request("bridge", i, close=i == len(BRIDGE) - 1)
        item.prompt = prompt
        params = item.sampling_params
        params.height, params.width, params.num_frames = HEIGHT, WIDTH, FRAMES
        params.seed, params.num_inference_steps = seed, steps
        tick = params.extra_args[tick_key]
        tick["prompt"] = prompt
        tick["controls"][0]["data"]["camera_trajectory"] = camera
        items.append(item)
    return items


def profile_staging(torch, device, durations):
    from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState

    original = ARDiffusionSegmentedKVState.stage_replacement

    def measured(state, *args, **kwargs):
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        result = original(state, *args, **kwargs)
        torch.cuda.synchronize(device)
        durations.append((time.perf_counter_ns() - start) / 1e6)
        return result

    return patch.object(ARDiffusionSegmentedKVState, "stage_replacement", measured)


def rollout(torch, config, pipeline, seed, steps, policy, profile):
    from tests.e2e.accuracy.test_hy_nomas_sampling import request
    from vllm_omni.diffusion.distributed.utils import get_local_device
    from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
    from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
    from vllm_omni.platforms import current_omni_platform

    device = get_local_device()
    capacity = len(BRIDGE) * ((FRAMES - 1) // 4 + 1)
    pipeline.ar_config = replace(
        pipeline.ar_config, height=HEIGHT, width=WIDTH, history_mode=policy,
        max_latent_frames=capacity, max_total_latent_frames=capacity,
        max_segments=len(BRIDGE), max_total_segments=len(BRIDGE), history_latent_frames=BUDGET,
        history_archive_max_bytes=64 * 1024**3 if policy in ARCHIVED else 0,
        history_archive_max_frames=capacity,
    )
    gc.collect()
    torch.cuda.empty_cache()
    runner = ARDiffusionModelRunner(None, config, device)
    runner.pipeline = pipeline
    runner.ar_diffusion_kv_config = ARDiffusionKVConfig(enable=True, gpu_memory_fraction=0.01, warmup_cudagraph=False)
    runner._preallocate_kv_cache(available_bytes=current_omni_platform.mem_get_info()[0])
    pool = runner.kv_cache.manager.block_pool
    free_before = pool.get_num_free_blocks()
    items = make_requests(request, AR_DIFFUSION_TICK_KEY, seed, steps)
    calls, ticks = [], []
    frame_count, archive = 0, None
    torch.distributed.barrier()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory = {"start_allocated_bytes": torch.cuda.memory_allocated(device),
              "start_reserved_bytes": torch.cuda.memory_reserved(device)}
    memory["peak_allocated_bytes"] = memory["start_allocated_bytes"]
    memory["peak_reserved_bytes"] = memory["start_reserved_bytes"]
    try:
        with profile_staging(torch, device, calls) if profile else nullcontext():
            rollout_start = time.perf_counter_ns()
            for i, item in enumerate(items):
                start = time.perf_counter_ns()
                result = runner.execute_model(item)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i == len(items) - 1:
                    torch.cuda.synchronize(device)
                    latency_ms = (time.perf_counter_ns() - rollout_start) / 1e6
                if result.error:
                    raise RuntimeError(result.error)
                video = result.output["payload"]["video"]
                meta = result.output["metadata"]["hy_nomas"]
                if (meta["frame_start"] != frame_count or meta["num_frames"] != len(video)
                        or video.shape != (len(video), HEIGHT, WIDTH, 3) or str(video.dtype) != "uint8"
                        or meta["history_mode"] != policy):
                    raise ValueError(f"Unexpected {policy} output at tick {i}")
                frame_count += len(video)
                # The native primary worker resets its peak counters on each request.
                memory["peak_allocated_bytes"] = max(
                    memory["peak_allocated_bytes"], torch.cuda.max_memory_allocated(device)
                )
                memory["peak_reserved_bytes"] = max(
                    memory["peak_reserved_bytes"], torch.cuda.max_memory_reserved(device)
                )
                if i == 0 and policy in ARCHIVED:
                    archive = pipeline._ar_sessions["bridge"].history_archive
                    if archive is None:
                        raise ValueError(f"Missing CPU archive for {policy}")
                expected_calls = (i + 1) if profile and policy in ARCHIVED else 0
                if len(calls) != expected_calls:
                    raise ValueError(f"Unexpected number of restore calls at tick {i}: {len(calls)}")
                expected_archived_frames = (i + 1) * ((FRAMES - 1) // 4 + 1) if policy in ARCHIVED else 0
                if (meta["archive_latent_frames"] != expected_archived_frames
                        or (meta["archive_payload_bytes"] > 0) != (policy in ARCHIVED)):
                    raise ValueError(f"Unexpected CPU archive metadata for {policy} at tick {i}")
                ticks.append({
                    "host_execute_ms": elapsed, "stage_replacement_ms": calls[-1] if expected_calls else None,
                    **{k: meta[k] for k in ("frame_start", "num_frames", "withheld_frames", "history_tokens",
                                            "archive_payload_bytes", "archive_latent_frames")},
                })
                del video, result
        cleanup = {"free_blocks_before": free_before, "free_blocks_after": pool.get_num_free_blocks(),
                   "runner_sessions": len(runner._sessions), "pipeline_sessions": len(pipeline._ar_sessions),
                   "archive_bytes_after_close": archive.payload_bytes if archive else 0}
        if (frame_count != len(BRIDGE) * FRAMES or ticks[-1]["withheld_frames"] != 0
                or cleanup["free_blocks_after"] != free_before or runner._sessions or pipeline._ar_sessions
                or (archive is not None and (archive.records or archive.frames or archive.payload_bytes))):
            raise ValueError(f"Incomplete output or unreleased session for {policy}: {cleanup}")
        return {"rank": torch.distributed.get_rank(), "latency_ms": latency_ms, "ticks": ticks,
                "gpu_memory": memory, "cleanup": cleanup}
    finally:
        for session_id in tuple(runner._sessions):
            runner.close_session(session_id)
        if "bridge" in pipeline._ar_sessions:
            pipeline.close_ar_diffusion_session("bridge")


def merge_ranks(ranks, seed, repeat, order, policy, profile):
    ticks = []
    for group in zip(*(rank["ticks"] for rank in ranks), strict=True):
        common = ("frame_start", "num_frames", "withheld_frames", "history_tokens", "archive_latent_frames")
        if any(len({tick[k] for tick in group}) != 1 for k in common):
            raise ValueError("SP ranks disagree on emitted frames, tokens or archive frame count")
        measured = [tick["stage_replacement_ms"] for tick in group]
        ticks.append({
            **{k: group[0][k] for k in common},
            "max_rank_host_execute_ms": max(tick["host_execute_ms"] for tick in group),
            "archive_payload_bytes_all_ranks": sum(tick["archive_payload_bytes"] for tick in group),
            "stage_replacement_ms": max(measured) if profile and policy in ARCHIVED else None,
        })
    result = {
        "seed": seed, "repeat": repeat, "order": order, "policy": policy, "ticks": ticks,
        "latency_ms": max(r["latency_ms"] for r in ranks),
        "gpu_memory": {k: max(r["gpu_memory"][k] for r in ranks) for k in ranks[0]["gpu_memory"]},
        "cpu_archive": {"peak_committed_bytes_all_ranks": max(t["archive_payload_bytes_all_ranks"] for t in ticks)},
        "cleanup": [r["cleanup"] for r in ranks], "ranks": ranks,
    }
    if profile:
        events = [tick["stage_replacement_ms"] for tick in ticks if tick["stage_replacement_ms"] is not None]
        result.update(stage_replacement_calls_per_rank=len(events), stage_replacement_ms=sum(events))
    return result


def spread(values):
    return {"n": len(values), "min": min(values), "median": median(values), "max": max(values)}


def aggregate(runs, profile_runs):
    summaries, ratios = {}, {}
    by_key = {(run["seed"], run["repeat"], run["policy"]): run for run in runs}
    for policy in POLICIES:
        group = [run for run in runs if run["policy"] == policy]
        summaries[policy] = {
            "latency_ms": spread([r["latency_ms"] for r in group]),
            "peak_allocated_bytes": spread([r["gpu_memory"]["peak_allocated_bytes"] for r in group]),
            "peak_reserved_bytes": spread([r["gpu_memory"]["peak_reserved_bytes"] for r in group]),
            "peak_committed_archive_bytes_all_ranks": spread([r["cpu_archive"]["peak_committed_bytes_all_ranks"]
                                                             for r in group]),
        }
        profiles = [r["stage_replacement_ms"] for r in profile_runs if r["policy"] == policy]
        if profiles:
            summaries[policy]["profiled_stage_replacement_ms"] = spread(profiles)
        ratios[policy] = {}
        for baseline in ("full", "recent"):
            ratios[policy][baseline] = spread([
                by_key[r["seed"], r["repeat"], baseline]["latency_ms"] / r["latency_ms"] for r in group
            ])
    return summaries, ratios


DEFINITIONS = {
    "latency_ms": "Maximum of two rank wall times over one continuous six-tick rollout. Timing starts after one rank "
                  "barrier and CUDA synchronization, and ends after the last native execute_model and CUDA sync. "
                  "Includes host RGB output, final close, inter-tick metadata checks, counters and dropping prior RGB. "
                  "Excludes request construction, model/pool setup, warm-ups, encoding and I/O. A warm model starts "
                  "each rollout with a fresh runner, empty session and newly preallocated KV. Measures neither HTTP "
                  "service throughput nor a long-lived warm allocator. Per-tick host return timings are diagnostic.",
    "gpu_memory": "PyTorch CUDA allocator bytes on the worker device. Start includes weights and policy-specific "
                  "preallocated KV. Peak takes the largest post-request allocator high-water mark (the native primary "
                  "worker resets counters before each forward) and start reading. Run-level fields take the largest rank.",
    "cpu_archive": "Post-commit CPU KV and masks from worker metadata. Peak is the largest same-tick sum across "
                   "ranks. RSS, temporary buffers and Python metadata are outside this counter.",
    "stage_replacement_ms": "Separate pass. CUDA-synchronized wall time of SegmentedKVState.stage_replacement "
                            "includes page allocation, lazy CPU row packing, H2D, page writes and validation. "
                            "Excludes D2H archive writes, history selection, mask building, rollback, rank agreement "
                            "and publication. Rollout total sums the maximum rank duration per tick. No call = 0 total.",
    "paired_ratios": "For a matched seed and repeat, baseline latency / policy latency. Values above 1 favor "
                     "the policy. Each summary gives count, minimum, median and maximum over matched blocks.",
    "rng": "Native production RNG for each policy. Prompts, controls, seed and shape match. Noise tensors are "
           "not replayed or hashed during performance measurements.",
}


def run_command(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def identify_source(root, helper, manifest):
    root, helper = root.resolve(), helper.resolve()
    helper.relative_to(root)  # Ensure the imported test helper belongs to the same checkout or export.
    info = {"git_head": None, "tracked_worktree_changes": None, "verified_source_manifest": None}
    try:
        if Path(run_command("git", "-C", str(root), "rev-parse", "--show-toplevel")).resolve() == root:
            info["git_head"] = run_command("git", "-C", str(root), "rev-parse", "HEAD")
            info["tracked_worktree_changes"] = run_command("git", "-C", str(root), "status", "--porcelain",
                                                           "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        pass
    if manifest:
        expected = json.loads(manifest.read_text())
        if not expected["files"] or str(helper.relative_to(root)) not in expected["files"]:
            raise ValueError("Source manifest is missing the test helper")
        for name, digest in expected["files"].items():
            path = (root / name).resolve()
            path.relative_to(root)
            data = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if actual != digest:
                raise ValueError(f"Source blob differs from manifest: {name}")
        info["verified_source_manifest"] = {"commit": expected["commit"], "files_checked": len(expected["files"]),
                                            "manifest_sha256": sha256(manifest)}
    return info


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def benchmark(args, torch):
    import vllm
    from tests.e2e.accuracy import test_hy_nomas_sampling
    from vllm_omni.diffusion.models.hy_nomas import pipeline_hy_nomas

    dist = torch.distributed
    rank, world = dist.get_rank(), dist.get_world_size()
    local = torch.cuda.get_device_properties(torch.cuda.current_device())
    gpu = {"rank": rank, "name": local.name, "memory_bytes": local.total_memory, "capability": [local.major, local.minor],
           "uuid": str(local.uuid) if getattr(local, "uuid", None) else None}
    gpus = [None] * world
    dist.all_gather_object(gpus, gpu)
    partial = args.output.with_name(args.output.name + ".partial")
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(f"Use a new --output path; {args.output} already exists")
        partial.touch(exist_ok=False)
        root = Path(pipeline_hy_nomas.__file__).resolve().parents[4]
        source = identify_source(root, Path(test_hy_nomas_sampling.__file__).resolve(), args.source_manifest)
        try:
            driver = run_command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").splitlines()
        except (OSError, subprocess.CalledProcessError):
            driver = None
        result = {
            "schema_version": 1, "complete": False,
            "configuration": {"model": identify_model(args.model, args.weights_manifest), "seeds": args.seeds,
                              "steps": args.steps, "warmups_per_policy": args.warmups, "repeats_per_seed": args.repeats,
                              "profile_repeats_per_seed": args.profile_repeats, "policies": POLICIES, "bridge": BRIDGE,
                              "height": HEIGHT, "width": WIDTH, "frames_per_tick": FRAMES, "history_budget": BUDGET,
                              "dtype": "bfloat16", "sp_size": world, "guidance_scale": 1},
            "environment": {**source, "pytorch": str(torch.__version__), "vllm": getattr(vllm, "__version__", None),
                            "cuda": torch.version.cuda, "driver": driver, "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
                            "python": platform.python_version(), "platform": platform.platform(), "gpus": gpus,
                            "benchmark_sha256": sha256(Path(__file__))},
            "metric_definitions": DEFINITIONS, "runs": [], "profile_runs": [], "summaries": {}, "paired_ratios": {},
        }
        write_json(partial, result)
    dist.barrier()
    config, pipeline = test_hy_nomas_sampling.load_pipeline(world)
    phases = [("warmups", args.seeds[:1], args.warmups), ("runs", args.seeds, args.repeats),
              ("profile_runs", args.seeds, args.profile_repeats)]
    for phase, seeds, repeats in phases:
        for seed, repeat, order, policy in schedule(seeds, repeats):
            if rank == 0:
                print(f"{phase} seed={seed} repeat={repeat} order={order} policy={policy}", flush=True)
            profile = phase == "profile_runs"
            row = rollout(torch, config, pipeline, seed, args.steps, policy, profile)
            if phase == "warmups":
                continue
            ranks = [None] * world
            dist.all_gather_object(ranks, row)
            if rank == 0:
                result[phase].append(merge_ranks(ranks, seed, repeat, order, policy, profile))
                write_json(partial, result)
    if rank == 0:
        result["summaries"], result["paired_ratios"] = aggregate(result["runs"], result["profile_runs"])
        result["complete"] = True
        write_json(args.output, result)
        partial.unlink()
    dist.barrier()


def main():
    args = parse_args()
    if not args.model.is_dir():
        raise ValueError("--model must be an existing model directory")
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world != 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
        raise RuntimeError("Use torchrun --standalone --nproc-per-node=2 on one two-GPU node")
    os.environ["HY_NOMAS_MODEL"] = str(args.model.resolve())
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel, init_distributed_environment, initialize_model_parallel,
    )

    try:
        init_distributed_environment(world_size=world, rank=int(os.environ["RANK"]), local_rank=int(os.environ["LOCAL_RANK"]))
        initialize_model_parallel(sequence_parallel_size=world, ulysses_degree=world)
        with set_current_vllm_config(VllmConfig()), torch.no_grad():
            benchmark(args, torch)
    finally:
        try:
            destroy_model_parallel()
        finally:
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
