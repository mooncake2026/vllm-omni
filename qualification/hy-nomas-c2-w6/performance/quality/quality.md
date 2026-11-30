# Paired visual-quality results for Hy-Nomas archived history

The four-step primary evaluation found a target-return benefit over `recent` in two inspected scene/seed pairs. Each archive policy recovered the target in the same number of pairs as `full`, with a different outcome on the bridge and sculpture. Overall visual quality remains open pending independent review of the originals. [C2 PR #10317](https://github.com/vllm-project/vllm-omni/pull/10317)

The original evaluation covered 12 scenes, three seeds (42, 123, 2026), five policies and two step counts, for 360 lossless clips. Each scene/seed/step comparison used the same model, prompt, camera controls, resolution and replayed random tensors verified on both ranks. All clips were generated on C2 commit `b7f1c494454eefbb6168e4de3a9417067bef25bb`. The source observations and input receipts are pinned to evidence commit `5c643ccc3f42fd27af9aa194487194f2ff537fed`. [Original evidence and reproduction instructions](https://github.com/mooncake2026/vllm-omni/tree/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6)

## Target reappearance

The bridge, cyclist, sculpture and workshop scenes had fixed-frame target annotations. A pair entered the denominator when all five policies showed the target initially (frame 20) and all five lacked it at both middle samples (125 and 177). A clear sighting at either return sample (250 or 286) counts as one return. An ambiguous fragment receives no credit. Only the bridge and sculpture yielded eligible pairs. The other eight matrix scenes had no annotations under this rule. [Frame inspection protocol](https://github.com/mooncake2026/vllm-omni/blob/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6/frame-inspection.md) · [Source labels](https://github.com/mooncake2026/vllm-omni/blob/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6/frame-inspection.json)

| Steps | Eligible / screened pairs | `full` | `recent` | `uniform` | `recent_mix_uniform` | `temporal_context` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (primary) | 4/12 | 2/4 | 0/4 | 2/4 | 2/4 | 2/4 |
| 8 (control) | 5/12 | 3/5 | 0/5 | 5/5 | 2/5 | 5/5 |

At four steps, all three archive policies returned a bridge at seed 2026, although its span, supports or position relative to the boulder changed. At sculpture seed 123, only `full` returned the ring sculpture. At sculpture seed 2026, `full` and all three archive policies returned an identifiable ring. At bridge seed 123, all five policies produced only ambiguous fragments at the sampled return frames. This post-hoc screen measures target visibility at sampled frames. Geometry, identity, spatial position and control timing require separate review. [Case notes and timestamps](https://github.com/mooncake2026/vllm-omni/blob/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6/observations.md)

## Motion at segment boundaries

A boundary gets flagged when its mean absolute RGB change between adjacent frames is at least 8 on the 0–255 scale and at least twice the median of its eight neighboring frame changes. Each policy had 174 eligible boundaries at each step count after the two scripted workshop cuts were excluded for each seed. Positive differences mean the archive policy had more flags. Camera movement, texture and lighting can also trigger the detector. [Source boundary flags](https://github.com/mooncake2026/vllm-omni/blob/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6/motion-boundaries.json)

| Steps | Archive policy | Difference vs. `full`, percentage points [95% interval] | Difference vs. `recent`, percentage points [95% interval] |
| ---: | --- | ---: | ---: |
| 4 | `uniform` | +4.07 [−0.74, +8.89] | +4.44 [0.00, +10.00] |
| 4 | `recent_mix_uniform` | −3.33 [−10.00, +3.33] | −2.96 [−9.07, +3.15] |
| 4 | `temporal_context` | −7.96 [−12.96, −3.15] | −7.59 [−11.67, −4.44] |
| 8 | `uniform` | +2.22 [−7.78, +11.11] | −0.74 [−9.63, +7.78] |
| 8 | `recent_mix_uniform` | +3.15 [−2.22, +9.07] | +0.19 [−5.56, +6.11] |
| 8 | `temporal_context` | +7.04 [+3.15, +10.56] | +4.07 [−3.52, +11.67] |

Within each step count, each contrast pairs policies by scene and seed, averages the three seed-level differences and gives each of the 12 scenes equal weight. Pointwise percentile intervals resample 12 whole scenes with replacement, preserving their seeds and policies (50,000 draws, RNG seed 10317). These descriptive intervals have no multiple-comparison adjustment. The direction for `temporal_context` reversed with step count. It flagged 54 boundaries versus 67 for `full` at four steps, and 94 versus 82 at eight steps. Whether viewers perceive those changes as disruptive remains an open question.

## Human review and reproduction

The proposed protocol calls for two independent reviewers to score blinded lossless originals and record each severe failure. All 720 clip-level rating entries across 144 forms were empty at the evidence revision. Formal acceptance still requires reviewer scores, team agreement on the proposed thresholds, and adjudication of the worst cases. [Review protocol](https://github.com/mooncake2026/vllm-omni/blob/5c643ccc3f42fd27af9aa194487194f2ff537fed/qualification/hy-nomas-c2-w6/review.md)

To reproduce the tables, place the linked `frame-inspection.json` and `motion-boundaries.json` from the pinned evidence revision in the same directory. Run the following command from this supplement with Python 3 and NumPy (verified with NumPy 2.0.2). The script checks the SHA-256 of both inputs before use. [Computed results](paired-results.json)

```sh
python3 paired_quality.py "$EVIDENCE_DIR" > reproduced.json
diff -u paired-results.json reproduced.json
```
