# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Match the recent policy's retained video-frame count before the bridge revisit."""
import argparse
import gc
import json
import os
from pathlib import Path

import torch

from tests.e2e.accuracy.test_hy_nomas_sampling import load_pipeline
from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from w6 import run_clip


@torch.no_grad()
def evaluate(args, rank, world):
    config, pipeline = load_pipeline(world)
    scene = json.loads((args.root / "scenes.json").read_text())["bridge"]
    for steps in (4, 8):
        for seed in (42, 123, 2026):
            name = f"bridge-seed{seed}-{steps}step"
            prior = args.root / "results" / name
            assert (prior / "complete.json").is_file()
            dest = args.root / "recent-frame-control" / name
            if (dest / "complete.json").exists():
                continue
            assert not any(dest.glob("*/original.mkv")), dest
            tape, reference = [{} for _ in scene["prompts"]], []
            for mode in ("full", "recent"):
                run_clip(args, scene, seed, steps, mode, pipeline, config, tape, reference, dest / mode)
                gc.collect()
                torch.accelerator.empty_cache()
            torch.distributed.barrier()
            if rank == 0:
                cells = {}
                for r in range(world):
                    for mode in ("full", "recent"):
                        prior_full = json.loads((prior / "full" / f"rank-{r}.json").read_text())
                        rerun = json.loads((dest / mode / f"rank-{r}.json").read_text())
                        assert prior_full["inputs"] == rerun["inputs"]
                        if mode == "full":
                            assert prior_full["rgb_sha256"] == rerun["rgb_sha256"]
                        else:
                            history = rerun["turns"][3]  # last committed history before the first return prompt
                            assert history["retained_positions"] == list(range(34,52)), history
                            cells[f"rank-{r}"] = dict(rgb_sha256=rerun["rgb_sha256"],
                                retained_positions=history["retained_positions"],history_tokens=history["history_tokens"],
                                noise_turns_compared=len(rerun["inputs"]))
                assert cells["rank-0"] == cells["rank-1"]
                (dest / "complete.json").write_text(json.dumps(cells,indent=2)+"\n")
            torch.distributed.barrier()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args = p.parse_args()
    args.height, args.width, args.frames, args.budget = 384, 640, 49, 29
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    try:
        init_distributed_environment(world_size=world,rank=rank,local_rank=int(os.environ["LOCAL_RANK"]))
        initialize_model_parallel(sequence_parallel_size=world,ulysses_degree=world)
        with set_current_vllm_config(VllmConfig()):
            evaluate(args,rank,world)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
