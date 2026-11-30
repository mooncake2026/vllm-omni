# Reproduce the long-history measurements

The production revision is `b7f1c494454eefbb6168e4de3a9417067bef25bb` and the model is `tencent/Hy-Nomas-Diffusers@a1ae04d11ae4ea176d1f76de634c115944f9882d`. Install the revision's test and GPU dependencies. The benchmark verifies 2,567 source blobs and ten weight shard hashes. `BENCH` denotes this evidence directory, `MODEL` the local model directory and `OUT` an empty writable directory. Run from the production source root. Set `CUDA_VISIBLE_DEVICES` to the two target devices in the desired rank order, or the four target devices for SP4.

```sh
export PYTHONPATH="$PWD:$BENCH${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

Each SP2 call takes one seed. Jobs used seeds 42, 123 and 2026 with order offsets 0, 2 and 4, respectively. In the four-policy 60-tick schedule these offsets are interpreted modulo four. Every formal configuration had two repetitions per seed, with policy order rotated again in the second repetition. The three SP2 jobs ran on disjoint hardware pairs. Keep hardware assignments fixed for all comparisons within a seed.

```sh
# Example for seed 42, 10 ticks, four denoising steps.
python3 -m torch.distributed.run --nnodes=1 --node-rank=0 --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port="$UNUSED_PORT" "$BENCH/bench_long.py" \
  --model "$MODEL" --source-manifest "$BENCH/source-tree.json" --weights-manifest "$BENCH/weights.json" \
  --ticks 10 --steps 4 --height 384 --width 640 --frames 49 --chunk-cap-latents 13 \
  --seed 42 --order-offset 0 --repeats 2 --warmups 1 --warmup-ticks 3 \
  --pair-label pairA --concurrency-label shared-node-sp2-three-pairs --output "$OUT/n10s4-pairA.json"
```

SP2 also ran 10 ticks at eight steps, 11 ticks at four steps, and 60 ticks at four steps. For the 60-tick generation runs, pass `--policies recent uniform recent_mix_uniform temporal_context`. A separate SP2 check on seed 42 used `--ticks 60 --steps 4 --policies full --warmups 0 --repeats 1` to record capacity admission. Use a fresh output name and distinct local rendezvous port for each concurrent job.

SP4 uses the four-rank runner and four local devices. On a single fixed hardware group use `--nproc-per-node=4`, `"$BENCH/sp4/bench_long.py" --sp-size 4`, `--ticks 20`, `--seeds 42 123 2026 --order-offset 0`, `--pair-label quadAB --concurrency-label shared-node-one-sp4`. Run the four-step and eight-step jobs sequentially, retaining all five policies and the two repetitions. Keep the model, chunk limits, precision and shape common. The SP4 worker validates the partition of attention heads and spatial tokens.

## Recalculate from the recorded measurements

From this directory use Python 3.10+ for the following commands. Filenames select closed worker jobs, and the wildcard for the two-rank records includes the capacity failure. The verifier checks ranks, frame continuity and delayed frames, timing, session cleanup, hashes and policy order. The window calculation subtracts offsets on each individual rank before taking the maximum across ranks.

```sh
python3 -B verify_long.py records/*-pair*.json.gz --prefix 4 6 10 12 18 24 36 48 59 --window 6 > sp2-result.json
python3 -B sp4/verify_long.py records/*-quad*.json.gz --prefix 4 6 10 12 18 24 36 48 59 --window 6 > sp4-result.json
gzip -dc summaries/sp2.json.gz | diff -u - sp2-result.json
gzip -dc summaries/sp4.json.gz | diff -u - sp4-result.json
python3 -B format_long.py --summary sp2-result.json --summary sp4-result.json --records records/*.json.gz --lang en
python3 -B device_checks.py --samples device-samples.jsonl.gz --output rechecked-devices.json records/*.json.gz
python3 -B contention_sensitivity.py --observations rechecked-devices.json --window 6 --output rechecked-sensitivity.json records/*.json.gz
```

The published records replace physical device UUIDs with null after private verification of stable assignments, distinct ranks, and sequential reuse of devices across SP2 and SP4. The associated attestation covers configuration, timings, memory and every measured row.
