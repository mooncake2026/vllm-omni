# Long-history latency in Hy-Nomas C2

In the four-GPU 20-tick test, `recent_mix_uniform` at 8 steps reached 1.060× the speed of `full` (range 1.055–1.070×), and `temporal_context` at 8 steps reached 1.044× the speed of `full` (range 1.020–1.054×). Both were faster in all six paired blocks. At four steps on four GPUs, recent_mix_uniform completed open ticks 14–19 at 1.103× the speed of full (range 1.093–1.105×, 6/6 wins). Across the same complete videos its ratio was 0.992× (0/6 wins).

| GPUs | Ticks | Denoising steps | Closed vs full | Late window vs full | Closed vs recent |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 10 | 4 | 0.876–0.906× | 0.901–0.921× | 0.795–0.823× |
| 2 | 10 | 8 | 0.952–0.979× | 0.991–1.011× | 0.840–0.863× |
| 2 | 11 | 4 | 0.881–0.898× | 0.904–0.918× | 0.796–0.814× |
| 2 | 60 | 4 | — | — | 0.666–0.773× |
| 4 | 20 | 4 | 0.953–0.992× | 1.020–1.103× | 0.843–0.876× |
| 4 | 20 | 8 | 1.029–1.060× | 1.151–1.216× | 0.878–0.907× |

Each table entry spans the three archived policies' median paired speed ratios. Ratios above 1 favor the candidate. Detailed tables list each policy's range and win count.

At 60 ticks each bounded rollout emitted 2,940 RGB frames (122.5 s at 24 fps). Median generation time was 99.01 s for recent, 148.67 s for uniform, 128.56 s for recent_mix_uniform and 142.97 s for temporal_context. The SP2 full-history admission probe required 152.45 GiB per rank with 34.50 GiB available on the reporting rank after model load. It generated no frames or latency ratio.

## Four-GPU results

The following values are paired ratios relative to full history. The first value measures the entire closed session. The second measures the last six open ticks. Parentheses give candidate wins over matched trials.

4 steps — `uniform` 0.953× (0/6), 1.020× (5/6) · `recent_mix_uniform` 0.992× (0/6), 1.103× (6/6) · `temporal_context` 0.970× (0/6), 1.052× (6/6).

8 steps — `uniform` 1.029× (5/6), 1.151× (6/6) · `recent_mix_uniform` 1.060× (6/6), 1.216× (6/6) · `temporal_context` 1.044× (6/6), 1.176× (6/6).

| Steps | Policy | All matches | Screened matches | Sole worker at every sample |
| --- | --- | ---: | ---: | ---: |
| 4 steps | `uniform` | 0.953× (0/6) | 0.953× (0/6) | n=0 |
| 4 steps | `recent_mix_uniform` | 0.992× (0/6) | 0.992× (0/6) | n=0 |
| 4 steps | `temporal_context` | 0.970× (0/6) | 0.970× (0/6) | n=0 |
| 8 steps | `uniform` | 1.029× (5/6) | 1.029× (5/6) | n=0 |
| 8 steps | `recent_mix_uniform` | 1.060× (6/6) | 1.059× (5/5) | n=0 |
| 8 steps | `temporal_context` | 1.044× (6/6) | 1.044× (6/6) | n=0 |

Filtering out missing or disputed device snapshots and matches with other or unidentified processes retained 5 comparisons for recent_mix_uniform at SP4/eight steps. Its median ratio vs full was 1.059× (5/5 wins). Requiring the worker to be the only process at every observed instant retained 0 matches because of device guardian activity.

## Workload and measurement

The measured boundary is the native worker from first execute_model entry through final synchronized RGB delivery and session close. It excludes model and KV-pool setup, file encoding, network transport and HTTP queueing. Each tick synchronizes the worker device, and each open prefix reports its actual emitted frames. The final tick includes decoder flush. Late windows end one tick before close. They contain the last min(6, floor((ticks−1)/2)) open ticks. Each rank's interval is measured before taking the maximum across ranks.

All jobs used production commit `b7f1c494454eefbb6168e4de3a9417067bef25bb`, BF16, 640×384, 49 requested frames per tick, an 18-latent history budget and the six original bridge prompt/camera pairs in repeated order. The shared chunk capacity was the smallest supported configuration that fits these 13-latent requests (nominal 10, effective maximum 14). Each policy received a three-tick warmup with its full-length pool. Full, recent and the three sampled modes retain different actual history. GPU counts are never crossed to form a ratio. The earlier six-tick experiment used different chunk-capacity and instrumentation settings and remains a separate reference.

Two L20Zs per job ran in three parallel hardware groups, one seed per group. A later four-L20Z job ran seeds 42, 123 and 2026 in sequence using the same devices for each policy. Measurements describe these worker deployments and this repeated bridge sequence. The separate W6 visual evaluation used replayed random tensors. These worker timings do not determine perceived quality or HTTP throughput.

The campaign completed 174 timed rollouts and 67 warmups on one shared node. Each baseline/candidate pair used the same physical group, seed, repeat, policy-independent capacity settings, resolution and prompt/control sequence. Two repeats per seed rotated the policy order. All timed runs used native production RNG. The monitor collected 1007 six-device snapshots with median interval 5.3 s. Across job-specific timed-window snapshots, 1174 contained a guardian on a target device and 3 contained another or unidentified process. These are job/snapshot counts. Short-lived processes and node-level CPU/memory contention can escape sampling. The sensitivity analysis recomputes the closed and late ratios after removing affected matches and gives the sample size under each filter.

## Policy results and reproducibility

Ratios divide baseline time by policy time within the same GPU group, seed and repeat. Each cell gives the median, [min–max] and faster runs / paired runs. Closed sessions include the decoder flush. Late windows end before the final tick. GPU memory is the median rollout peak of allocated PyTorch memory on the highest rank by usage. CPU memory is the median peak of committed archive bytes summed over all ranks, in GiB for both columns.

#### SP2 · 640×384 · 4 steps · 10 ticks

Each completed rollout emitted 490 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 6–9.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 6 | 17.939 | — | 0.905× [0.899–0.928] 0/6 | — | 0.859× [0.845–0.877] 0/6 | 70.88 | 0.00 |
| `recent` | 6 | 16.278 | 1.106× [1.077–1.112] 6/6 | — | 1.164× [1.141–1.184] 6/6 | — | 49.15 | 0.00 |
| `uniform` | 6 | 20.473 | 0.876× [0.810–0.888] 0/6 | 0.795× [0.729–0.824] 0/6 | 0.901× [0.835–0.913] 0/6 | 0.774× [0.707–0.801] 0/6 | 59.79 | 18.13 |
| `recent_mix_uniform` | 6 | 19.799 | 0.906× [0.898–0.917] 0/6 | 0.823× [0.817–0.841] 0/6 | 0.921× [0.907–0.933] 0/6 | 0.790× [0.778–0.808] 0/6 | 59.79 | 18.13 |
| `temporal_context` | 6 | 19.939 | 0.899× [0.805–0.904] 0/6 | 0.814× [0.742–0.831] 0/6 | 0.921× [0.821–0.927] 0/6 | 0.789× [0.709–0.808] 0/6 | 59.79 | 18.13 |

#### SP2 · 640×384 · 4 steps · 11 ticks

Each completed rollout emitted 539 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 6–10.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 6 | 21.132 | — | 0.908× [0.885–0.924] 0/6 | — | 0.846× [0.819–0.871] 0/6 | 73.30 | 0.00 |
| `recent` | 6 | 19.192 | 1.102× [1.082–1.130] 6/6 | — | 1.182× [1.148–1.220] 6/6 | — | 49.20 | 0.00 |
| `uniform` | 6 | 23.990 | 0.881× [0.796–0.908] 0/6 | 0.796× [0.724–0.807] 0/6 | 0.906× [0.808–0.941] 0/6 | 0.768× [0.686–0.772] 0/6 | 60.80 | 19.94 |
| `recent_mix_uniform` | 6 | 23.584 | 0.898× [0.798–0.928] 0/6 | 0.814× [0.738–0.824] 0/6 | 0.918× [0.840–0.955] 0/6 | 0.770× [0.732–0.790] 0/6 | 60.80 | 19.94 |
| `temporal_context` | 6 | 24.027 | 0.882× [0.782–0.898] 0/6 | 0.798× [0.717–0.810] 0/6 | 0.904× [0.763–0.940] 0/6 | 0.768× [0.664–0.783] 0/6 | 60.80 | 19.94 |

#### SP2 · 640×384 · 4 steps · 60 ticks

Each completed rollout emitted 2,940 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 54–59.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recent` | 6 | 99.008 | — | — | — | — | 49.16 | 0.00 |
| `uniform` | 6 | 148.667 | — | 0.666× [0.531–0.674] 0/6 | — | 0.648× [0.498–0.656] 0/6 | 68.23 | 108.77 |
| `recent_mix_uniform` | 6 | 128.560 | — | 0.773× [0.715–0.777] 0/6 | — | 0.757× [0.712–0.768] 0/6 | 68.23 | 108.77 |
| `temporal_context` | 6 | 142.966 | — | 0.693× [0.684–0.703] 0/6 | — | 0.667× [0.654–0.681] 0/6 | 68.23 | 108.77 |

#### SP2 · 640×384 · 8 steps · 10 ticks

Each completed rollout emitted 490 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 6–9.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 6 | 25.798 | — | 0.882× [0.876–0.884] 0/6 | — | 0.829× [0.820–0.831] 0/6 | 70.88 | 0.00 |
| `recent` | 6 | 22.760 | 1.134× [1.131–1.141] 6/6 | — | 1.207× [1.203–1.219] 6/6 | — | 49.15 | 0.00 |
| `uniform` | 6 | 27.130 | 0.952× [0.884–0.965] 0/6 | 0.840× [0.782–0.847] 0/6 | 0.991× [0.922–1.017] 3/6 | 0.820× [0.766–0.838] 0/6 | 59.79 | 18.13 |
| `recent_mix_uniform` | 6 | 26.358 | 0.979× [0.964–0.988] 0/6 | 0.863× [0.850–0.868] 0/6 | 1.011× [0.996–1.029] 5/6 | 0.838× [0.825–0.844] 0/6 | 59.79 | 18.13 |
| `temporal_context` | 6 | 26.869 | 0.961× [0.901–0.979] 0/6 | 0.849× [0.791–0.859] 0/6 | 1.002× [0.938–1.021] 4/6 | 0.831× [0.773–0.843] 0/6 | 59.79 | 18.13 |

#### SP4 · 640×384 · 4 steps · 20 ticks

Each completed rollout emitted 980 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 14–19.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 6 | 38.194 | — | 0.885× [0.882–0.885] 0/6 | — | 0.785× [0.783–0.787] 0/6 | 69.67 | 0.00 |
| `recent` | 6 | 33.775 | 1.130× [1.129–1.134] 6/6 | — | 1.274× [1.271–1.277] 6/6 | — | 46.49 | 0.00 |
| `uniform` | 6 | 40.105 | 0.953× [0.900–0.955] 0/6 | 0.843× [0.793–0.845] 0/6 | 1.020× [0.975–1.025] 5/6 | 0.801× [0.763–0.806] 0/6 | 55.95 | 36.26 |
| `recent_mix_uniform` | 6 | 38.496 | 0.992× [0.985–0.993] 0/6 | 0.876× [0.872–0.879] 0/6 | 1.103× [1.093–1.105] 6/6 | 0.865× [0.860–0.867] 0/6 | 55.95 | 36.26 |
| `temporal_context` | 6 | 39.388 | 0.970× [0.959–0.976] 0/6 | 0.857× [0.848–0.864] 0/6 | 1.052× [1.040–1.062] 6/6 | 0.825× [0.816–0.836] 0/6 | 55.95 | 36.26 |

#### SP4 · 640×384 · 8 steps · 20 ticks

Each completed rollout emitted 980 frames. 3 seeds, 2 repeats per seed. The late window covers ticks 14–19.

| Policy | Runs | Median closed s | Closed vs full | Closed vs recent | Late vs full | Late vs recent | GPU GiB | CPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 6 | 54.900 | — | 0.854× [0.851–0.858] 0/6 | — | 0.736× [0.730–0.739] 0/6 | 69.67 | 0.00 |
| `recent` | 6 | 46.920 | 1.171× [1.166–1.175] 6/6 | — | 1.358× [1.354–1.370] 6/6 | — | 46.49 | 0.00 |
| `uniform` | 6 | 53.270 | 1.029× [0.996–1.038] 5/6 | 0.878× [0.852–0.887] 0/6 | 1.151× [1.122–1.157] 6/6 | 0.844× [0.829–0.852] 0/6 | 55.95 | 36.26 |
| `recent_mix_uniform` | 6 | 51.582 | 1.060× [1.055–1.070] 6/6 | 0.907× [0.900–0.916] 0/6 | 1.216× [1.211–1.223] 6/6 | 0.894× [0.888–0.904] 0/6 | 55.95 | 36.26 |
| `temporal_context` | 6 | 52.499 | 1.044× [1.020–1.054] 6/6 | 0.892× [0.873–0.898] 0/6 | 1.176× [1.148–1.189] 6/6 | 0.864× [0.848–0.874] 0/6 | 55.95 | 36.26 |

A `full` attempt at SP2, 640×384, 4 steps and 60 ticks (49 requested frames/tick) encountered a capacity limit. This attempt contributes no paired latency.

Each public record in `records` contains the timed rollouts, the warmups, all rank-local and merged per-tick receipts and the production-source and model fingerprints. The capacity probe has a separate failure record. Physical GPU UUIDs were removed after verifying the original assignments. Timing and allocation fields are preserved. Machine-readable results include [device observations](device-observations.json), [contention sensitivity](contention-sensitivity.json) and the [device identity attestation](device-identity.json). [Reproduction instructions](reproduce.md)
