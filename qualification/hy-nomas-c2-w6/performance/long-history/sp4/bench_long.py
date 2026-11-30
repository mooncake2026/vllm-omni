# SPDX-License-Identifier: Apache-2.0
"""Native Hy-Nomas history benchmark for two or four Ulysses ranks on one node."""
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
from threading import Thread

# Also allow the original local evidence layout.
sys.path.append(str(Path(__file__).resolve().parents[2] / "public"))
import bench_history as base

HELPER_HASH = "c4f4e874ee8b70d4d9bb95db38fb2720cff90ef5e91d703ef760f5bbb9b731b1"
SESSION = "bridge"
COMMON = ("tick", "close", "frame_start", "num_frames", "withheld_frames", "history_tokens", "archive_latent_frames")
MAX_FIELDS = ("latency_ms", "cumulative_ms", "start_offset_ms", "peak_allocated_bytes", "peak_reserved_bytes")


def chunk_limits(requested):
    # Production merges a tail shorter than half the nominal size, increasing the effective maximum.
    nominal = 16 if requested is None else next(n for n in range(1, requested + 1)
                                                if n + max(0, n // 2 - 1) >= requested)
    return nominal, nominal + max(0, nominal // 2 - 1)


def args_from_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--source-manifest", required=True, type=Path)
    p.add_argument("--weights-manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="New final JSON path; use a different path for retries")
    p.add_argument("--ticks", type=int, required=True, help="Number of ticks in a closed measured session")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--frames", type=int, default=49)
    p.add_argument("--chunk-cap-latents", type=int, help="Smallest desired native deployment chunk capacity; "
                   "actual limit is rounded up to a representable value (13 -> 14, nominal 10). Omit for nominal 16.")
    p.add_argument("--steps", type=int, choices=(4, 6, 8), default=4)
    p.add_argument("--sp-size", type=int, choices=(2, 4), help="Ulysses rank count, defaults to torchrun WORLD_SIZE")
    p.add_argument("--seeds", "--seed", dest="seeds", nargs="+", type=int, default=[42])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--policies", nargs="+", choices=base.POLICIES, default=list(base.POLICIES))
    p.add_argument("--warmups", type=int, default=1, help="Untimed-for-comparison rollouts per policy")
    p.add_argument("--warmup-ticks", type=int, default=3, help="Warmup length, capped at --ticks; capacity stays fixed")
    p.add_argument("--archive-gib", type=int, default=64, help="Per-rank CPU archive quota on sampled policies")
    p.add_argument("--order-offset", type=int, default=0, help="Rotate the starting policy for this job")
    p.add_argument("--pair-label")
    p.add_argument("--concurrency-label")
    a = p.parse_args()
    if a.sp_size is None:
        a.sp_size = int(os.getenv("WORLD_SIZE", 2))
    if a.sp_size not in (2, 4) or 16 % a.sp_size:
        p.error("The benchmark supports SP2 or SP4 and the degree must divide all 16 native attention heads")
    if min(a.ticks, a.repeats, a.warmup_ticks, a.archive_gib) < 1 or a.warmups < 0:
        p.error("ticks, repeats, warmup-ticks and archive-gib must be positive; warmups must be nonnegative")
    if a.chunk_cap_latents is not None and a.chunk_cap_latents < 1:
        p.error("chunk-cap-latents must be a positive integer")
    nominal, cap = chunk_limits(a.chunk_cap_latents)
    if a.frames < 5 or (a.frames - 1) % 4 or (a.frames - 1) // 4 + 1 > cap:
        p.error(f"frames must be 4*n + 1 with n >= 1 and fit one native chunk (maximum {cap} latents)")
    if "recent" in a.policies and nominal > base.BUDGET:
        p.error("The native recent policy requires nominal chunk size <= its history budget (18)")
    if any(n < 32 or n % 32 for n in (a.width, a.height)):
        p.error("height and width must be positive multiples of 32")
    if len(set(a.seeds)) != len(a.seeds) or any(s < 0 or s >= 2**63 for s in a.seeds):
        p.error("seeds must be distinct integers in [0,2**63)")
    if len(set(a.policies)) != len(a.policies):
        p.error("policies must be distinct")
    return a


def plan(a):
    for phase, seeds, repeats, n_ticks in (
        ("warmups", a.seeds[:1], a.warmups, min(a.warmup_ticks, a.ticks)),
        ("runs", a.seeds, a.repeats, a.ticks),
    ):
        for repeat in range(repeats):
            for seed_index, seed in enumerate(seeds):
                for order in range(len(a.policies)):
                    policy = a.policies[(a.order_offset + repeat + seed_index + order) % len(a.policies)]
                    yield dict(phase=phase, seed=seed, repeat=repeat, order=order, policy=policy, n_ticks=n_ticks)


def configuration(a):
    nominal, cap = chunk_limits(a.chunk_cap_latents)
    return dict(ticks=a.ticks, height=a.height, width=a.width, frames_per_tick=a.frames, steps=a.steps,
                seeds=a.seeds, repeats_per_seed=a.repeats, warmups_per_policy=a.warmups,
                warmup_ticks=min(a.warmup_ticks, a.ticks), policies=a.policies, order_offset=a.order_offset,
                history_budget=base.BUDGET, archive_gib_per_rank=a.archive_gib, sp_size=a.sp_size, dtype="bfloat16",
                guidance_scale=1, bridge=base.BRIDGE, pair_label=a.pair_label, concurrency_label=a.concurrency_label,
                requested_chunk_cap_latents=a.chunk_cap_latents, chunk_latent_frames=nominal, max_chunk_latent_frames=cap)


class Journal:
    """One append-only stream per rank. Disk I/O runs outside the GPU-driving thread."""
    def __init__(self, path):
        self.path = path
        self.queue = SimpleQueue()
        self.error = None
        self.thread = Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        try:
            with self.path.open("x", buffering=1) as stream:
                while True:
                    record = self.queue.get()
                    if record is None:
                        break
                    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        except Exception as exc:
            self.error = exc

    def emit(self, event, state, **fields):
        if self.error is not None:
            raise OSError(f"Rank journal write failed: {self.error}")
        self.queue.put({"event": event, "utc_ns": time.time_ns(), **state, **fields})

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise OSError(f"Rank journal write failed: {self.error}")


def requests(request, tick_key, a, cell):
    items = []
    for i in range(cell["n_ticks"]):
        prompt, camera = base.BRIDGE[i % len(base.BRIDGE)]
        item = request(SESSION, i, close=i + 1 == cell["n_ticks"])
        item.prompt = prompt
        params = item.sampling_params
        params.height, params.width, params.num_frames = a.height, a.width, a.frames
        params.seed, params.num_inference_steps = cell["seed"], a.steps
        tick = params.extra_args[tick_key]
        tick["prompt"] = prompt
        tick["controls"][0]["data"]["camera_trajectory"] = camera
        items.append(item)
    return items


def rollout(a, cell, state, journal, torch, cfg, pipeline):
    from tests.e2e.accuracy.test_hy_nomas_sampling import request
    from vllm_omni.diffusion.distributed.utils import get_local_device
    from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
    from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
    from vllm_omni.platforms import current_omni_platform

    dev = get_local_device()
    policy = cell["policy"]
    archived = policy in base.ARCHIVED
    latents = (a.frames - 1) // 4 + 1
    total = a.ticks * latents
    nominal, cap = chunk_limits(a.chunk_cap_latents)
    # Native deployment validation requires max_latent_frames >= nominal chunk size, including short probes.
    pipeline.ar_config = replace(
        pipeline.ar_config, height=a.height, width=a.width, history_mode=policy,
        chunk_latent_frames=nominal, max_latent_frames=max(total, nominal), max_total_latent_frames=total,
        max_segments=a.ticks, max_total_segments=a.ticks, history_latent_frames=base.BUDGET,
        history_archive_max_bytes=a.archive_gib * 1024**3 if archived else 0, history_archive_max_frames=total)
    capacity = {key: getattr(pipeline.ar_config, key) for key in
                ("max_latent_frames", "max_total_latent_frames", "max_segments", "max_total_segments",
                 "chunk_latent_frames", "max_chunk_latent_frames")}
    if pipeline.ar_config.max_chunk_latent_frames != cap:
        raise ValueError("Loaded production chunk-cap formula differs from benchmark metadata")
    spec = pipeline.ar_diffusion_kv_cache_spec()
    capacity.update(history_budget=base.BUDGET, max_retained_tokens=spec.segmented.max_retained_tokens,
                    max_pending_tokens=spec.segmented.max_pending_tokens)
    state["stage"] = "preallocate"
    gc.collect()
    torch.cuda.empty_cache()
    available = current_omni_platform.mem_get_info()[0]
    journal.emit("preallocate", state, capacity=capacity, free_device_bytes=available)
    runner = ARDiffusionModelRunner(None, cfg, dev)
    runner.pipeline = pipeline
    runner.ar_diffusion_kv_config = ARDiffusionKVConfig(enable=True, gpu_memory_fraction=0.01, warmup_cudagraph=False)
    runner._preallocate_kv_cache(available_bytes=available)
    pool = runner.kv_cache.manager.block_pool
    pre = dict(free_blocks=pool.get_num_free_blocks(), allocated_bytes=torch.cuda.memory_allocated(dev),
               reserved_bytes=torch.cuda.memory_reserved(dev))
    journal.emit("pool_ready", state, preallocated=pre)
    items = requests(request, AR_DIFFUSION_TICK_KEY, a, cell)
    archive, emitted, ticks = None, 0, []
    state["stage"] = "start_barrier"
    torch.cuda.synchronize(dev)
    torch.distributed.barrier()
    torch.cuda.synchronize(dev)
    start_utc, roll_start = None, None
    for idx, item in enumerate(items, start=1):
        state["stage"] = f"execute_tick_{idx}"
        torch.cuda.reset_peak_memory_stats(dev)
        start_alloc = torch.cuda.memory_allocated(dev)
        start_res = torch.cuda.memory_reserved(dev)
        if idx == 1:
            start_utc = time.time_ns()
        tick_start = time.perf_counter_ns()
        if idx == 1:
            roll_start = tick_start
        result = runner.execute_model(item)
        torch.cuda.synchronize(dev)
        tick_end = time.perf_counter_ns()
        if idx == len(items):
            end_utc = time.time_ns()
        if result.error:
            raise RuntimeError(result.error)
        video = result.output["payload"]["video"]
        meta = result.output["metadata"]["hy_nomas"]
        closed = idx == len(items)
        if (meta["frame_start"] != emitted or meta["num_frames"] != len(video) or
                video.shape != (len(video), a.height, a.width, 3) or str(video.dtype) != "uint8" or
                meta["history_mode"] != policy or meta["withheld_frames"] != idx * a.frames - emitted - len(video)):
            raise ValueError(f"Incorrect decoded output at tick {idx}")
        emitted += len(video)
        expected_archive = idx * latents if archived else 0
        if (meta["archive_latent_frames"] != expected_archive or (meta["archive_payload_bytes"] > 0) != archived):
            raise ValueError(f"Unexpected archive metadata at tick {idx}")
        if idx == 1 and archived and not closed:
            archive = pipeline._ar_sessions[SESSION].history_archive
            if archive is None:
                raise ValueError("Expected a live native CPU archive")
        tick = dict(tick=idx, close=closed, frame_start=meta["frame_start"], num_frames=len(video),
                    withheld_frames=meta["withheld_frames"], history_tokens=meta["history_tokens"],
                    archive_latent_frames=meta["archive_latent_frames"], archive_payload_bytes=meta["archive_payload_bytes"],
                    peak_allocated_bytes=max(start_alloc, torch.cuda.max_memory_allocated(dev)),
                    peak_reserved_bytes=max(start_res, torch.cuda.max_memory_reserved(dev)),
                    start_offset_ms=(tick_start - roll_start) / 1e6, latency_ms=(tick_end - tick_start) / 1e6,
                    cumulative_ms=(tick_end - roll_start) / 1e6)
        ticks.append(tick)
        journal.emit("tick", state, measurement=tick)
        del video, result
    state["stage"] = "cleanup_check"
    cleanup = dict(free_blocks_before=pre["free_blocks"], free_blocks_after=pool.get_num_free_blocks(),
                   runner_sessions=len(runner._sessions), pipeline_sessions=len(pipeline._ar_sessions),
                   archive_bytes_after_close=archive.payload_bytes if archive is not None else 0)
    if (emitted != len(items) * a.frames or ticks[-1]["withheld_frames"] or cleanup["free_blocks_before"] !=
            cleanup["free_blocks_after"] or runner._sessions or pipeline._ar_sessions or
            (archive is not None and (archive.records or archive.frames or archive.payload_bytes))):
        raise ValueError(f"Incomplete final output or unreleased session: {cleanup}")
    return dict(rank=state["rank"], ticks=ticks, wall_ms=ticks[-1]["cumulative_ms"], started_utc_ns=start_utc,
                ended_utc_ns=end_utc, capacity=capacity, preallocated=pre, cleanup=cleanup,
                archive_reference_observed=archive is not None)


def merge(cell, ranks, sp_size):
    if len(ranks) != sp_size or [r["rank"] for r in ranks] != list(range(sp_size)):
        raise ValueError(f"Expected measurements for every rank in SP{sp_size}")
    if any(r["capacity"] != ranks[0]["capacity"] or len(r["ticks"]) != cell["n_ticks"] for r in ranks):
        raise ValueError("SP ranks disagree on the configured capacity or tick count")
    ticks = []
    for local_ticks in zip(*(r["ticks"] for r in ranks)):
        first = local_ticks[0]
        if any(t[k] != first[k] for t in local_ticks[1:] for k in COMMON):
            raise ValueError(f"Metadata differs across SP ranks at tick {first['tick']}")
        tick = {k: first[k] for k in COMMON}
        tick.update({k: max(t[k] for t in local_ticks) for k in MAX_FIELDS})
        tick["archive_payload_bytes_all_ranks"] = sum(t["archive_payload_bytes"] for t in local_ticks)
        ticks.append(tick)
    return {**cell, "started_utc_ns": min(r["started_utc_ns"] for r in ranks),
            "ended_utc_ns": max(r["ended_utc_ns"] for r in ranks), "wall_ms": max(r["wall_ms"] for r in ranks),
            "ticks": ticks, "ranks": ranks}


DEFINITIONS = {
    "workload": "The same six prompt/camera pairs cycle in order. Each policy uses the native production RNG, cache, "
                "attention and output path. Budget 18 is a policy setting, not an equal actual token count.",
    "timing": "Each rank times execute_model through CUDA device synchronization and host RGB return; no disk video "
              "encoding. Cumulative time is from entry into the first execute_model to the synchronized output of the "
              "current tick, including inter-tick checks, counter reads and enqueueing of background journal records. "
              "No timing of model/pool construction, rank gathering or mean of rank latencies. The merged time is "
              "the maximum rank elapsed. For suffix windows, subtract offsets within each rank before taking the max.",
    "close": "Only the last tick of a rollout flushes the decoder tail and closes the native session. Open prefix "
             "timings have outstanding withheld frames. Compare equally closed sessions or identically open prefixes.",
    "memory": "Per-tick PyTorch allocator peak on each rank, including each tick's starting allocation; CPU archive "
              "is committed payload after that tick summed across all ranks, excluding temporary buffers and RSS.",
    "capacity": "Each invocation sizes native KV for its measured tick count and frame settings; warmups use the "
                "same pool limits even when shorter. Capacity or OOM failures end the job without substituting a "
                "different policy, shape or context length. A full run draws noise sized to its configured capacity.",
}


def run(a, torch, state, journal, result, partial):
    import vllm
    from tests.e2e.accuracy import test_hy_nomas_sampling as sampling
    from vllm_omni.diffusion.models.hy_nomas import pipeline_hy_nomas

    dist, rank = torch.distributed, state["rank"]
    local = torch.cuda.get_device_properties(torch.cuda.current_device())
    gpu = dict(rank=rank, name=local.name, memory_bytes=local.total_memory, capability=[local.major, local.minor],
               uuid=str(local.uuid) if getattr(local, "uuid", None) else None)
    if dist.get_world_size() != a.sp_size:
        raise RuntimeError("torch distributed world size differs from the configured Ulysses degree")
    gpus = [None] * a.sp_size
    dist.all_gather_object(gpus, gpu)
    if [g["rank"] for g in gpus] != list(range(a.sp_size)):
        raise ValueError("Incomplete rank inventory")
    uuids = [g["uuid"] for g in gpus if g["uuid"]]
    if len(set(uuids)) != len(uuids):
        raise ValueError("Two ranks report the same physical GPU UUID")
    state["stage"] = "fingerprints"
    if rank == 0:
        helper_hash = base.sha256(Path(base.__file__))
        if helper_hash != HELPER_HASH:
            raise ValueError("bench_history.py differs from the verified six-tick benchmark helper")
        root = Path(pipeline_hy_nomas.__file__).resolve().parents[4]
        source = base.identify_source(root, Path(sampling.__file__), a.source_manifest)
        model = base.identify_model(a.model, a.weights_manifest)
        model.pop("root")
        result["configuration"]["model"] = model
        try:
            driver = base.run_command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").splitlines()
        except (OSError, subprocess.CalledProcessError):
            driver = None
        result["environment"] = {**source, "gpus": gpus, "pytorch": str(torch.__version__),
                                 "vllm": getattr(vllm, "__version__", None), "cuda": torch.version.cuda,
                                 "driver": driver, "python": platform.python_version(), "platform": platform.platform(),
                                 "omp_num_threads": os.getenv("OMP_NUM_THREADS"), "benchmark_sha256": base.sha256(Path(__file__)),
                                 "helper_sha256": helper_hash}
        base.write_json(partial, result)
    dist.barrier()
    state["stage"] = "model_load"
    cfg, pipeline = sampling.load_pipeline(a.sp_size)
    frame_tokens = ((a.height // pipeline.s_ratio // pipeline.patch_size[1])
                    * (a.width // pipeline.s_ratio // pipeline.patch_size[2]))
    if (pipeline.sp_size != a.sp_size or pipeline.heads_num != 16 or
            pipeline.heads_num % a.sp_size or frame_tokens <= 0 or frame_tokens % a.sp_size):
        raise ValueError(f"Invalid native Ulysses partition: SP{a.sp_size}, {pipeline.heads_num} heads, "
                         f"{frame_tokens} spatial tokens/frame")
    if rank == 0:
        result["configuration"]["attention_heads"] = pipeline.heads_num
        result["configuration"]["spatial_tokens_per_frame"] = frame_tokens
    for cell in plan(a):
        state.update(cell, stage="rollout_setup")
        if rank == 0:
            result["current"] = dict(cell)
            base.write_json(partial, result)
            print(" ".join(f"{k}={v}" for k, v in cell.items()), flush=True)
        journal.emit("begin", state)
        local_row = rollout(a, cell, state, journal, torch, cfg, pipeline)
        state["stage"] = "rank_gather"
        rows = [None] * a.sp_size
        dist.all_gather_object(rows, local_row)
        if rank == 0:
            merged = merge(cell, rows, a.sp_size)
            result[cell["phase"]].append(merged)
            result["current"] = None
            base.write_json(partial, result)
        journal.emit("rollout_complete", state, cleanup=local_row["cleanup"], wall_ms=local_row["wall_ms"])
    state["stage"] = "final_barrier"
    journal.close()
    dist.barrier()
    if rank == 0:
        result.update(complete=True, ended_utc_ns=time.time_ns())
        base.write_json(a.output, result)
        partial.unlink()


def main():
    a = args_from_cli()
    if int(os.getenv("WORLD_SIZE", 0)) != a.sp_size or int(os.getenv("LOCAL_WORLD_SIZE", 0)) != a.sp_size:
        raise RuntimeError(f"Use torchrun with {a.sp_size} ranks on one node")
    rank = int(os.environ["RANK"])
    state = dict(rank=rank, stage="initialize")
    partial = a.output.with_name(a.output.name + ".partial")
    journal_dir = a.output.with_name(a.output.name + ".journal")
    result = dict(schema_version=1, kind="hy_nomas_long_history", complete=False, started_utc_ns=time.time_ns(),
                  configuration=configuration(a), metric_definitions=DEFINITIONS, runs=[], warmups=[], current=None)
    if rank == 0:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        if a.output.exists() or partial.exists():
            raise FileExistsError(f"Use a new output path: {a.output}")
        journal_dir.mkdir(exist_ok=False)
        base.write_json(partial, result)
    os.environ["HY_NOMAS_MODEL"] = str(a.model.resolve())
    journal = None
    try:
        import torch
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm_omni.diffusion.distributed.parallel_state import (
            destroy_distributed_environment, destroy_model_parallel, init_distributed_environment,
            initialize_model_parallel,
        )

        init_distributed_environment(world_size=a.sp_size, rank=rank, local_rank=int(os.environ["LOCAL_RANK"]))
        try:
            initialize_model_parallel(sequence_parallel_size=a.sp_size, ulysses_degree=a.sp_size)
            torch.distributed.barrier()
            journal = Journal(journal_dir / f"rank-{rank}.jsonl")
            with set_current_vllm_config(VllmConfig()), torch.no_grad():
                run(a, torch, state, journal, result, partial)
        finally:
            try:
                destroy_model_parallel()
            finally:
                destroy_distributed_environment()
    except BaseException as exc:
        failure = dict(**state, type=type(exc).__name__, message=str(exc), utc_ns=time.time_ns())
        if journal_dir.is_dir():
            base.write_json(journal_dir / f"failure-rank-{rank}.json", failure)
        if rank == 0:
            result.update(complete=False, failure=failure)
            base.write_json(partial, result)
        raise
    finally:
        if journal is not None and journal.thread.is_alive():
            journal.close()


if __name__ == "__main__":
    main()
