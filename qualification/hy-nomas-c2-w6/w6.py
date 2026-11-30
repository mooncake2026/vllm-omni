# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate a five-policy paired cell on the production Hy-Nomas worker (torchrun)."""

import argparse
import gc
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from tests.e2e.accuracy.test_hy_nomas_sampling import load_pipeline, request
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
from vllm_omni.platforms import current_omni_platform

MODES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
HERE = Path(__file__).resolve().parent


def digest(tensor):
    value = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return [str(tensor.dtype), list(tensor.shape), hashlib.sha256(memoryview(value)).hexdigest()]


def run_clip(args, scene, seed, steps, mode, pipeline, config, tape, reference, dest):
    rank = int(os.environ.get("RANK", 0))
    turns = len(scene["prompts"])
    full = mode == "full"
    capacity = turns * ((args.frames - 1) // 4 + 1)
    pipeline.ar_config = replace(
        pipeline.ar_config, height=args.height, width=args.width, history_mode=mode,
        max_latent_frames=capacity, max_segments=turns, max_total_latent_frames=capacity,
        max_total_segments=turns, history_latent_frames=args.budget,
        history_archive_max_bytes=64 * 1024**3 if mode in MODES[2:] else 0,
        history_archive_max_frames=capacity,
    )
    runner = ARDiffusionModelRunner(None, config, get_local_device())
    runner.pipeline = pipeline
    runner.ar_diffusion_kv_config = ARDiffusionKVConfig(enable=True, gpu_memory_fraction=0.01, warmup_cudagraph=False)
    runner._preallocate_kv_cache(available_bytes=current_omni_platform.mem_get_info()[0])
    forward, prepare, decode = pipeline._forward_chunk, pipeline.prepare_next_chunk, pipeline.post_decode
    randn = torch.randn
    traces, records = [], []
    pixels = hashlib.sha256()
    frame_count = 0
    dest.mkdir(parents=True, exist_ok=True)
    video = dest / "original.mkv"

    def prepare_paired(state):
        prepare(state)
        assert state.extra["hy_nomas_camera_override"] == camera
        assert tuple(state.extra["hy_nomas_request"].prompts) == (prompt,)
        native = state.latents
        native_hash = digest(native)
        if full:
            tape[index]["latent"] = native.detach().cpu()
        else:
            shared = tape[index]["latent"]
            assert shared.shape == native.shape and shared.dtype == native.dtype
            state.latents = shared.to(native.device)
        native_hashes["latent"] = native_hash

    def observe_forward(state, latents, timestep, *, commit):
        if not commit and state.step_in_chunk == 0:
            trace["latent"].append(digest(latents))
            pose = state.extra["hy_nomas_camera"]
            trace["camera"] = None if pose is None else digest(pose)
            trace["text"] = digest(state.prompt_embeds)
        return forward(state, latents, timestep, commit=commit)

    def observe_decode(state, **kwargs):
        generator = pipeline._session().generator

        def paired_randn(*pos, **kw):
            value = randn(*pos, **kw)
            if kw.get("generator") is generator:
                native_hashes["commit"] = digest(value)
                if full:
                    tape[index]["commit"] = value.detach().cpu()
                else:
                    shared = tape[index]["commit"]
                    assert shared.shape == value.shape and shared.dtype == value.dtype
                    value = shared.to(value.device)
                trace["commit"].append(digest(value))
            else:
                trace["decoder"].append(digest(value))
            return value

        with patch.object(torch, "randn", paired_randn):
            return decode(state, **kwargs)

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(pipeline, "prepare_next_chunk", prepare_paired))
        hooks.enter_context(patch.object(pipeline, "_forward_chunk", observe_forward))
        hooks.enter_context(patch.object(pipeline, "post_decode", observe_decode))
        if rank == 0:
            encoder = hooks.enter_context(subprocess.Popen([
                "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{args.width}x{args.height}", "-r", "24", "-i", "pipe:0", "-c:v", "libx264rgb",
                "-crf", "0", "-preset", "ultrafast", "-threads", "4", str(video),
            ], stdin=subprocess.PIPE))
        try:
            for index, (prompt, camera) in enumerate(zip(scene["prompts"], scene["camera"], strict=True)):
                trace = {"latent": [], "commit": [], "decoder": []}
                native_hashes = {}
                item = request("w6", index, close=index == turns - 1)
                params = item.sampling_params
                item.prompt = prompt
                params.height, params.width, params.seed = args.height, args.width, seed
                params.num_frames, params.num_inference_steps = args.frames, steps
                tick = params.extra_args[AR_DIFFUSION_TICK_KEY]
                tick["prompt"] = prompt
                tick["controls"][0]["data"]["camera_trajectory"] = camera
                result = runner.execute_model(item)
                if result.error:
                    raise RuntimeError(result.error)
                assert len(trace["latent"]) == len(trace["commit"]) == 1
                if full:
                    reference.append(trace)
                elif trace != reference[index]:
                    keys = [key for key in trace if trace[key] != reference[index][key]]
                    raise ValueError(f"Unpaired inputs at {mode} turn {index}: {keys}")
                traces.append(trace)
                meta = result.output["metadata"]["hy_nomas"]
                frames = result.output["payload"]["video"]
                assert meta["frame_start"] == frame_count and meta["num_frames"] == len(frames)
                if len(frames):
                    assert str(frames.dtype) == "uint8" and tuple(frames.shape[1:]) == (args.height, args.width, 3)
                    data = frames.tobytes()
                    pixels.update(data)
                    if rank == 0:
                        encoder.stdin.write(data)
                frame_count += len(frames)
                session = pipeline._ar_sessions.get("w6")
                positions = [f.position for f in session.history_frames] if session and mode != "full" else None
                records.append(dict(meta, turn=index, native_noise=native_hashes, retained_positions=positions))
                print(f"{dest.name} {mode} rank={rank} turn={index} emitted={frame_count}", flush=True)
            assert any(t["decoder"] for t in traces)
            assert frame_count == turns * args.frames and meta["withheld_frames"] == 0
            assert not runner._sessions and not pipeline._ar_sessions
        finally:
            if rank == 0:
                encoder.stdin.close()
            for session_id in tuple(runner._sessions):
                runner.close_session(session_id)
    if rank == 0:
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg encoder exited {encoder.returncode}")
        checksum = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-pix_fmt", "rgb24",
            "-c:v", "rawvideo", "-f", "hash", "-hash", "sha256", "-",
        ], text=True).strip()
        if checksum != f"SHA256={pixels.hexdigest()}":
            raise ValueError("Lossless video failed decoded RGB round trip")
    result = dict(mode=mode, seed=seed, steps=steps, dimensions=[args.height, args.width], frames=frame_count,
                  rgb_sha256=pixels.hexdigest(), inputs=traces, turns=records, budget=args.budget,
                  fps=24, prompts=scene["prompts"], camera=scene["camera"])
    (dest / f"rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def run(args):
    world = int(os.environ.get("WORLD_SIZE", 1))
    scenes = json.loads(args.scenes.read_text())
    config, pipeline = load_pipeline(world)
    for steps in args.steps:
        for name in args.scene or list(scenes):
            for seed in args.seeds:
                dest = args.output / f"{name}-seed{seed}-{steps}step"
                if (dest / "complete.json").is_file():
                    continue
                if any(dest.glob("*/original.mkv")):
                    raise FileExistsError(f"Incomplete output at {dest}; choose a fresh output root for retry")
                tape = [{} for _ in scenes[name]["prompts"]]
                reference = []
                for mode in MODES:
                    run_clip(args, scenes[name], seed, steps, mode, pipeline, config, tape, reference, dest / mode)
                    gc.collect()
                    torch.accelerator.empty_cache()
                torch.distributed.barrier()
                if int(os.environ.get("RANK", 0)) == 0:
                    for mode in MODES:
                        records = [json.loads((dest / mode / f"rank-{r}.json").read_text()) for r in range(world)]
                        assert all(r["inputs"] == records[0]["inputs"] for r in records)
                    (dest / "complete.json").write_text(json.dumps({"policies": MODES, "world_size": world}) + "\n")
                torch.distributed.barrier()


if __name__ == "__main__":
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel, init_distributed_environment, initialize_model_parallel,
    )

    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scenes", type=Path, default=HERE / "scenes.json")
    p.add_argument("--scene", action="append")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--steps", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--frames", type=int, default=49)
    p.add_argument("--budget", type=int, default=18)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    try:
        init_distributed_environment(world_size=world, rank=int(os.environ["RANK"]), local_rank=int(os.environ["LOCAL_RANK"]))
        initialize_model_parallel(sequence_parallel_size=world, ulysses_degree=world)
        with set_current_vllm_config(VllmConfig()):
            run(args)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
