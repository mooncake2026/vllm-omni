"""Summarize two independent W6 review forms after unblinding; never grant approval."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

POLICIES = ("uniform", "recent_mix_uniform", "temporal_context")


def scores(row):
    initials = row["initial_cues"]
    returns = row["return_scores"]
    judgments = [row["absent_in_middle"], row["severe_failure"], *initials]
    if not any(v is not None for v in [*judgments, *returns, row["motion"], row["timing"]]):
        return None
    if (len(initials) != 3 or len(returns) != 3 or any(type(v) is not bool for v in judgments)
            or any(type(v) is not int or v not in (0, 1, 2) for v in (row["motion"], row["timing"]))):
        raise ValueError(f"Incomplete or invalid rating: {row['clip_id']}")
    values = []
    for initial, value in zip(initials, returns):
        if initial:
            if type(value) is not int or value not in (0, 1, 2):
                raise ValueError(f"Established cue needs a return score: {row['clip_id']}")
            values.append(value)
        elif value is not None:
            raise ValueError(f"Unestablished cue must be marked unscorable: {row['clip_id']}")
    if row["severe_failure"] and (not row["note"] or type(row["worst_frame"]) is not int
                                  or not 0 <= row["worst_frame"] < 294):
        raise ValueError(f"Severe failure needs a frame and description: {row['clip_id']}")
    return {"memory": mean(values) if row["absent_in_middle"] and len(values) >= 2 else None,
            "motion": row["motion"], "timing": row["timing"], "severe": row["severe_failure"],
            "worst_frame": row["worst_frame"], "note": row["note"]}


def summarize(review):
    rows_read = blanks = 0
    differences = defaultdict(list)
    scenes = json.loads((review.parent / "scenes.json").read_text())
    counts = defaultdict(int)
    failures = []
    for key_file in sorted((review / "keys").glob("*.json")):
        cell = key_file.stem
        scene, tail = cell.rsplit("-seed", 1)
        seed, steps = tail.split("-")
        assert scene in scenes and steps in ("4step", "8step") and int(seed) in (42, 123, 2026)
        mapping = json.loads(key_file.read_text())
        assert sorted(mapping.values()) == sorted(("full", "recent", *POLICIES))
        raters = []
        for idx in (1, 2):
            form = review / "blind" / cell / f"reviewer-{idx}.jsonl"
            rows = [json.loads(line) for line in form.read_text().splitlines() if line.strip()]
            if len(rows) != len(mapping) or {r["clip_id"] for r in rows} != set(mapping):
                raise ValueError(f"Missing/duplicate clip IDs in {form}")
            ratings = {mapping[row["clip_id"]]: scores(row) for row in rows}
            blanks += sum(r is None for r in ratings.values())
            rows_read += len(ratings)
            raters.append(ratings)
        for policy in POLICIES:
            for control in ("recent", "full"):
                for feature in ("memory", "motion", "timing"):
                    group = steps, policy, control, feature
                    counts[group] += 1
                    delta = []
                    for rater in raters:
                        a, b = rater[policy], rater[control]
                        if a is not None and b is not None and a[feature] is not None and b[feature] is not None:
                            delta.append(a[feature] - b[feature])
                    if len(delta) == 2:
                        differences[group].append((scene, int(seed), mean(delta)))
            for idx,rater in enumerate(raters,1):
                a, f, r = rater[policy], rater["full"], rater["recent"]
                if a and a["severe"]:
                    failures.append({"cell":cell,"policy":policy,"rater":idx, "frame":a["worst_frame"],"note":a["note"],
                                     "candidate_only": (not f["severe"] and not r["severe"]) if f and r else None})
    summaries = []
    for (steps, policy, control, feature), attempted in sorted(counts.items()):
        matched = differences[steps,policy,control,feature]
        by_scene = {name:[d for n, _, d in matched if n == name] for name in scenes}
        means = [mean(vals) for vals in by_scene.values() if vals]
        enough = all(len(vals) >= 2 for vals in by_scene.values())
        ci = None
        if enough:
            rng = np.random.default_rng(20261130)
            samples = rng.choice(means, (10000,len(means)), replace=True).mean(axis=1)
            ci = np.percentile(samples, [2.5,97.5]).tolist()
        summaries.append({"steps":steps,"policy":policy,"baseline":control,"dimension":feature,
                          "expected_pairs":36,"generated_pairs":attempted,"matched_two_reviewer_pairs":len(matched),
                          "scene_scores":{n:{"n":len(v),"mean":mean(v) if v else None} for n,v in by_scene.items()},
                          "equal_scene_mean":mean(means) if means else None, "scene_bootstrap_95pct":ci,
                          "scene_median":float(np.median(means)) if means else None,
                          "minimum_scene":min(means) if means else None,
                          "worst_matched_cell":min(matched,key=lambda x:x[-1]) if matched else None})
    return {"forms_available":rows_read,"blank_ratings":blanks,"submitted_ratings":rows_read-blanks,
            "comparisons":summaries,"severe_failures_for_adjudication":failures,
            "status":"Descriptive scores only. Team approval and worst-case adjudication are external decisions."}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("review",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(summarize(args.review),indent=2)+"\n")
