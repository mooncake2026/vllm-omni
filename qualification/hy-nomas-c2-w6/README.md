# Paired Hy-Nomas history-policy evaluation

This directory accompanies vllm-project/vllm-omni#10317. Production source is b7f1c494454eefbb6168e4de3a9417067bef25bb (vllm_omni Git tree 2b3fe06c94725a43e0fe3cc8103527c81490473e). The evaluation uses the existing AR worker and the model loader from tests/e2e/accuracy/test_hy_nomas_sampling.py. The helper files in this directory are separate from the merge diff.

## Reproduce a paired cell

Use the production checkout at that revision and a separate directory containing these scripts. Supply the local Diffusers model path for tencent/Hy-Nomas-Diffusers@a1ae04d11ae4ea176d1f76de634c115944f9882d and the checkout's GPU dependencies. The observed run used two NVIDIA L20Z devices, BF16, PyTorch 2.14.0+cu130, vLLM 0.33.0 and Transformers 5.19.0.

```sh
export HY_NOMAS_MODEL=/path/to/Hy-Nomas-Diffusers
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 \
  --master_addr=127.0.0.1 --master_port=29765 \
  /path/to/qualification/w6.py --scene bridge --seeds 42 --steps 4 \
  --output /path/to/experiment/results
```

Use an empty output directory for a new experiment. Omitting scene, seeds and steps runs the declared 12 × 3 × 2 matrix with five policies per cell. Each clip contains 6 × 49 frames at 384 × 640 and 24 fps. The bounded policies use a nominal budget of 18 latent frames. Recent shares its retained-token budget with text, while the archived policies account for represented text separately. Full has space for all 78 latent frames and six segments. These configurations support a policy comparison at the stated limits. They are not equal-memory configurations.

Full runs first with its native noise. Each bounded run generates its ordinary noise, logs its digest and then replays the full run's actual initial latent and KV perturbation tensors. The first DiT call in each turn hashes the consumed input. The scoped post-decode probe hashes the perturbation returned to the production cache path and the actual decoder random draws, including padding. The per-turn traces include shape, dtype, byte hash, text-embedding digest and camera-embedding digest. The paired runner rejects a mismatch; each paired cell also compares input traces across SP ranks. Test hooks are confined to the worker process. This experiment isolates the effect of history selection under the full RNG stream.

Rank 0 records the actual emitted RGB24 frames with libx264rgb at CRF 0. Each original is decoded back to RGB24 and checked against the pre-encode hash. Frame counts and the final tail are checked on both ranks. For a second pass, put scenes.json at the experiment root and run:

```sh
python /path/to/qualification/inspect_originals.py /path/to/experiment
```

This independently checks every presentation timestamp and RGB byte, exports shuffled original clips and blank forms for two reviewers, and logs per-frame and per-turn RGB diagnostics. A frame difference locates a change; perceptual judgments require review of the originals. The blind mapping stays outside the reviewer folders. See review.md for the prospective, unapproved thresholds, scene validity rules, severe-failure handling and worst-case review. No human ratings have been supplied.

To export the per-rank-verified input receipts, RGB hashes and frame windows for inspection, run `python summarize.py /path/to/experiment /path/to/summary`. The motion table ranks the largest frame-to-frame RGB change above both controls at the same timestamp. Texture or deliberate camera motion can also produce a large value. Verify flagged windows in the originals. After both independent forms have been filled in, `python score_reviews.py /path/to/experiment/review scores.json` reports matched counts, paired differences, scene-bootstrap intervals and severe-failure records. Blank forms produce no ratings.

## Capacity-matched bridge control

The requested production policies budget text differently. Before the first return prompt in this six-turn protocol, native recent at K=18 retains 12 video frames and one text segment. The sampled modes each retain 18 video frames and the text for the represented segments. The supplementary `recent_frame_control.py` evaluates the original recent policy at K=29 for all six bridge seed/step combinations and asserts that it actually retained the 18 positions 34 through 51 at that point. It replays the same full-native tensors and verifies the repeated full RGB against the original cell. This comparison matches the recent video-frame count at the revisit boundary. The text history and total KV token count remain intrinsic to the policies. Run the helper with the same torchrun configuration as w6.py and the experiment root as its only argument.

## Motion triage

For each of the five turn boundaries per clip, the exploratory screen computes the mean absolute consecutive RGB change on a 0–255 scale. It flags changes at least 8 units and at least twice the median of the eight surrounding frame changes (four on either side, excluding the boundary). The two requested scene cuts in the workshop scenario are excluded, leaving 174 paired boundaries for each step count. This post-generation screen locates unusual changes; the proposed human motion gate is defined separately in review.md.
