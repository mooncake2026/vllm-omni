# C2 archived history on the native Hy-Nomas worker

Every archived policy took longer than both baselines in all 15 paired blocks at each step count. Median paired speed ratios across the three archived policies were as follows. 4 steps vs. `full` 0.872–0.876×, 4 steps vs. `recent` 0.843–0.849×, 8 steps vs. `full` 0.908–0.912×, 8 steps vs. `recent` 0.869–0.875×.

## Worker latency

Each row covers 15 timed rollouts of 294 RGB frames. Seconds are medians of the slower rank's wall time. Ratios divide baseline time by candidate time within each of three seeds and five repeats, then report the median and [minimum, maximum]. Values above 1 favor the row policy. The two step counts use the same devices, model and code.

| Steps | History policy | Median seconds | vs. full | vs. recent |
| ---: | --- | ---: | ---: | ---: |
| 4 | `full` | 10.816 | 1.000× | 0.969× [0.962, 0.978] |
| 4 | `recent` | 10.488 | 1.032× [1.022, 1.039] | 1.000× |
| 4 | `uniform` | 12.382 | 0.874× [0.858, 0.884] | 0.849× [0.833, 0.856] |
| 4 | `recent_mix_uniform` | 12.408 | 0.872× [0.854, 0.884] | 0.843× [0.827, 0.859] |
| 4 | `temporal_context` | 12.387 | 0.876× [0.863, 0.883] | 0.847× [0.835, 0.861] |
| 8 | `full` | 14.668 | 1.000× | 0.958× [0.951, 0.964] |
| 8 | `recent` | 14.047 | 1.044× [1.038, 1.052] | 1.000× |
| 8 | `uniform` | 16.158 | 0.908× [0.896, 0.926] | 0.869× [0.863, 0.881] |
| 8 | `recent_mix_uniform` | 16.079 | 0.911× [0.896, 0.927] | 0.873× [0.859, 0.889] |
| 8 | `temporal_context` | 16.040 | 0.912× [0.903, 0.930] | 0.875× [0.868, 0.889] |

Device process lists were sampled about every ten seconds. Both devices reported exactly one benchmark worker in 80/80 four-step and 117/117 eight-step samples taken during timed rounds. The longest intervals between observations were 112 s and 11 s, respectively. The device list and observations identify interference visible at sampling instants. The two worker UUIDs were verified against each other and across step counts before publication. Public files use rank labels and omit physical device UUIDs and the internal model directory.

## Resource measurements

At four steps, median peak allocated GPU memory was 55.83 GiB per device for the archived modes, 61.73 GiB for full and 50.51 GiB for recent. The archived modes used 10.88 GiB of committed CPU payload across both ranks. Median staging time in separate six-tick profiles spanned 1.29–1.39 s across both step counts.

The GPU columns show the median rollout peak on the larger of the two ranks. The CPU column reports the largest same-tick sum of committed KV and mask bytes across both ranks. The final column is the median of three separately instrumented rollouts. It sums the slower rank's staging time at each tick, including CPU packing, host-to-device transfer and page writes. Other archive costs, including device-to-host storage and history selection, also affect the main latency measure.

| Steps | History policy | Peak allocated (GiB) | Peak reserved (GiB) | CPU archive, both ranks (GiB) | Staging total (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | `full` | 61.73 | 63.29 | 0.00 | 0.00 |
| 4 | `recent` | 50.51 | 52.11 | 0.00 | 0.00 |
| 4 | `uniform` | 55.83 | 57.38 | 10.88 | 1390.68 |
| 4 | `recent_mix_uniform` | 55.83 | 57.38 | 10.88 | 1332.43 |
| 4 | `temporal_context` | 55.83 | 57.38 | 10.88 | 1288.19 |
| 8 | `full` | 61.73 | 63.29 | 0.00 | 0.00 |
| 8 | `recent` | 50.51 | 52.11 | 0.00 | 0.00 |
| 8 | `uniform` | 55.83 | 57.38 | 10.88 | 1385.86 |
| 8 | `recent_mix_uniform` | 55.83 | 57.38 | 10.88 | 1360.99 |
| 8 | `temporal_context` | 55.83 | 57.38 | 10.88 | 1362.76 |

## Reproduce

The worker loaded BF16 weights from `tencent/Hy-Nomas-Diffusers@a1ae04d11ae4ea176d1f76de634c115944f9882d` on two NVIDIA L20Z GPUs with SP2. Each rollout used six bridge prompt/camera pairs at 640×384, 49 requested frames per tick and 294 emitted frames overall. The nominal history budget was 18. Full keeps all available history. Recent and sampled modes can retain different numbers of video and text tokens at that setting. Python 3.12.3, PyTorch 2.14.0+cu130, CUDA 13.0, vLLM 0.33.0.

Check out C2 commit `b7f1c494454eefbb6168e4de3a9417067bef25bb`. Install its test and model dependencies, set `BENCH_DIR` to this evidence directory and `MODEL_DIR` to the matching local weights. From the source root, select the two target devices. Both distributed ranks rendezvous on a free loopback port on the same machine.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for s in 4 8; do
  port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
  python3 -m torch.distributed.run --nnodes=1 --node-rank=0 \
    --master-addr=127.0.0.1 --master-port="$port" --nproc-per-node=2 \
    "$BENCH_DIR/bench_history.py" --model "$MODEL_DIR" \
    --source-manifest "$BENCH_DIR/source-tree.json" --weights-manifest "$BENCH_DIR/weights.json" \
    --steps "$s" --seeds 42 123 2026 --warmups 1 --repeats 5 --profile-repeats 1 \
    --output "bench-${s}step.json" || exit 1
done
```

The benchmark reads and hashes all ten weight shards and 2,567 source blobs before timing. It prewarms each policy once, rotates policy order within each seed and repeat, and uses native production RNG. Each measured rollout starts with a warm model and a fresh, preallocated session. The synchronized window runs from the first worker request through the final native RGB output, with per-tick metadata checks and session close. Model loading, KV preallocation, file encoding, HTTP queueing and transport fall outside this window. The separate visual evaluation replayed the actual noise tensors. These six-tick worker runs cover a single workload, with no service-level or 120-second steady-state speed qualification.

To recompute the published summary from this directory, run the following commands in a clean output directory with Python 3. Set `BENCH_DIR` as above. The summary includes paired win counts and individual seed medians. An identifier warning in the public verifier reflects the intentional removal of physical device UUIDs.

```sh
for s in 4 8; do gzip -dc "$BENCH_DIR/bench-${s}step.json.gz" > "bench-${s}step.json"; done
python3 "$BENCH_DIR/check_measurements.py" bench-4step.json bench-8step.json > recomputed.json
diff -u "$BENCH_DIR/summary.json" recomputed.json
```

[Recomputed visual-quality contrasts](quality/quality.md) · [Original matched-noise W6 evidence](https://github.com/mooncake2026/vllm-omni/tree/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6)
