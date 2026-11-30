"""Collect paired input receipts, RGB hashes and timestamped motion triage from finished cells."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

MODES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")


def collect(root, out):
    scenes = json.loads((root / "scenes.json").read_text())
    expected = {f"{name}-seed{seed}-{steps}step" for name in scenes for seed in (42, 123, 2026) for steps in (4, 8)}
    out.mkdir(exist_ok=True, parents=True)
    cases = []
    motion = {}
    reviewed = []
    boundary_flags = []
    for stats_file in sorted((root / "review/statistics").glob("*.json")):
        case = stats_file.stem
        if case not in expected:
            raise ValueError(f"Unexpected cell {case}")
        path = root / "results" / case
        stat = json.loads(stats_file.read_text())
        complete = json.loads((path / "complete.json").read_text())
        assert complete["policies"] == list(MODES) and complete["world_size"] == 2
        assert stat["original_rgb_roundtrip"] and stat["pts_24fps"]
        scene = case.rsplit("-seed", 1)[0]
        cell = {"cell": case, "scene": scene, "policies": {}}
        actual = None
        for mode in MODES:
            a, b = (json.loads((path/mode/f"rank-{i}.json").read_text()) for i in range(2))
            assert a["inputs"] == b["inputs"]
            if actual is None:
                actual = a["inputs"]
            assert a["inputs"] == actual
            assert a["prompts"] == scenes[scene]["prompts"] and a["camera"] == scenes[scene]["camera"]
            assert a["mode"] == mode and a["frames"] == stat["frames"] == 294 and a["dimensions"] == [384,640]
            assert a["seed"] in (42,123,2026) and a["steps"] in (4,8)
            assert case == f"{scene}-seed{a['seed']}-{a['steps']}step"
            assert a["budget"] == 18 and a["fps"] == 24 and len(actual) == 6
            masks = [x["retained_positions"] for x in a["turns"]]
            cell["steps"], cell["seed"] = a["steps"], a["seed"]
            cell["policies"][mode] = {
                "rgb_sha256": a["rgb_sha256"],
                "rank1_rgb_sha256": b["rgb_sha256"],
                "native_noise": [x["native_noise"] for x in a["turns"]],
                "retained_positions_after_turn": masks,
                "history_tokens_after_turn": [x["history_tokens"] for x in a["turns"]],
                "frames_emitted": [x["num_frames"] for x in a["turns"]],
            }
        receipts = []
        for trace in actual:
            assert len(trace["latent"]) == len(trace["commit"]) == 1 and trace["decoder"]
            receipts.append({"first_dit_input": trace["latent"][0], "kv_perturbation": trace["commit"][0],
                             "decoder_draws": trace["decoder"], "text": trace["text"], "camera": trace["camera"]})
        cell["matched_rank_and_policy_inputs"] = receipts
        cell["native_full_vs_bounded"] = stat["native_full_vs_bounded"]
        cell["first_rgb_difference_from_full"] = stat["first_rgb_difference_from_full"]
        cell["paired_rgb_mae_per_turn"] = stat["paired_rgb_mae_per_turn"]
        cases.append(cell)
        by_mode = {k:np.array(v) for k,v in stat["motion_rgb_mae_per_frame"].items()}
        for t in (49, 98, 147, 196, 245):
            if scene == "workshop" and t in (49, 196):
                continue  # Explicitly requested scene cuts.
            scores = {}
            for mode, changes in by_mode.items():
                neighbors = [changes[t + delta - 1] for delta in (-4, -3, -2, -1, 1, 2, 3, 4)]
                median = float(np.median(neighbors))
                value = changes[t-1].item()
                scores[mode] = {"rgb_mae":value, "adjacent_median":round(median,5),
                                "flag":bool(value >= max(8, 2*median))}
            boundary_flags.append({"cell":case,"steps":cell["steps"],"frame":t,"modes":scores})
        for mode in MODES[2:]:
            excess = by_mode[mode] - np.maximum(by_mode["full"],by_mode["recent"])
            idx = int(np.argmax(excess))
            item = dict(cell=case, scene=scene, frame=idx+1, seconds=round((idx+1)/24,3),
                        rgb_mae={k:round(v[idx].item(),3) for k,v in by_mode.items() if k in (mode,"full","recent")},
                        excess_above_both=round(excess[idx].item(),3),
                        p95_by_mode={k:round(float(np.percentile(v,95)),3) for k,v in by_mode.items()})
            motion.setdefault(f"{a['steps']}step-{mode}", []).append(item)
        reviewed.append(case)
    with gzip.GzipFile(filename=str(out/"paired-inputs.jsonl.gz"), mode="wb", mtime=0) as log:
        for c in cases:
            log.write((json.dumps(c,separators=(",",":"))+"\n").encode())
    ranking = {k:sorted(v,key=lambda r:-r["excess_above_both"]) for k,v in motion.items()}
    (out/"motion-triage.json").write_text(json.dumps(ranking,indent=2)+"\n")
    by_profile = {(c["scene"], c["seed"], c["steps"]): c for c in cases}
    step_pairs = [(a, by_profile[(a["scene"], a["seed"], 8)]) for a in cases
                  if a["steps"] == 4 and (a["scene"], a["seed"], 8) in by_profile]
    step_matches = sum(a["matched_rank_and_policy_inputs"] == b["matched_rank_and_policy_inputs"]
                       for a, b in step_pairs)
    result = {"available_4_vs_8_controls":len(step_pairs),
              "identical_inputs_across_step_controls":step_matches, "expected_cells":len(expected),"verified_cells":len(cases),"verified_originals":len(cases)*5,
              "frames_per_clip":294,"matched_policy_turns":len(cases)*30,
              "production_commit":"b7f1c494454eefbb6168e4de3a9417067bef25bb",
              "model_snapshot":"a1ae04d11ae4ea176d1f76de634c115944f9882d",
              "rankwise_identical_rgb_clips":sum(p["rgb_sha256"] == p["rank1_rgb_sha256"] for c in cases for p in c["policies"].values()),
              "checked_sp_ranks":2,"steps":{s:sum(c["steps"]==s for c in cases) for s in (4,8)},
              "native_unequal_turns":{m:{k:sum(c["native_full_vs_bounded"][m][k] for c in cases)
                                         for k in ("latent","commit")} for m in MODES[1:]},
              "scene_coverage":{name:sum(c["scene"]==name for c in cases) for name in scenes},
              "pending_cells":sorted(expected-set(reviewed)),
              "largest_frame_changes_above_both_controls":{k:v[:3] for k,v in ranking.items()},
              "human_scores_used_by_this_audit":0}
    (out/"motion-boundaries.json").write_text(json.dumps(boundary_flags,separators=(",",":"))+"\n")
    boundary_summary = {}
    for steps in (4, 8):
        events = [e["modes"] for e in boundary_flags if e["steps"] == steps]
        boundary_summary[steps] = {"eligible_boundaries":len(events),
            "flags_by_mode":{m:sum(e[m]["flag"] for e in events) for m in MODES},
            "candidate_flag_and_both_controls_unflagged":{
                m:sum(e[m]["flag"] and not e["full"]["flag"] and not e["recent"]["flag"] for e in events)
                for m in MODES[2:]}}
    result["exploratory_motion_boundary_screen"] = boundary_summary
    (out/"matrix-summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["verified_cells"], result["verified_originals"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("root",type=Path)
    args.add_argument("output",type=Path)
    opts = args.parse_args()
    collect(opts.root,opts.output)
