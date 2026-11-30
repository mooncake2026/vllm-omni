"""Recompute the paired summaries from the two pinned W6 evidence files."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


POLICIES = ("full", "recent", "uniform", "recent_mix_uniform", "temporal_context")
BOOTSTRAP_DRAWS = 50_000
BOOTSTRAP_SEED = 10317
EVIDENCE_SHA256 = {
    "frame-inspection.json": "80eba0744ecd6d9e730534c8ca60a263b5740483a197b49164ce7d3d6aabce92",
    "motion-boundaries.json": "f741e7549ba1c9ad760a3d46f3158c42b65d42d6cfc72dbf8ef3d389738569fc",
}


def read_evidence(directory, name):
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != EVIDENCE_SHA256[name]:
        raise ValueError(f"{name} differs from the pinned W6 evidence")
    return json.loads(data)


def summarize_visibility(rows, steps):
    screened = [row for row in rows if row["cell"].endswith(f"-{steps}step")]
    eligible = [
        row for row in screened
        if all(labels["middle"] == "A" for labels in row["sampled_visibility"].values())
    ]
    return {
        "screened_cells": len(screened),
        "common_absence_cells": [row["cell"] for row in eligible],
        "clear_returns": {
            policy: sum(row["sampled_visibility"][policy]["return"] == "V" for row in eligible)
            for policy in POLICIES
        },
    }


def summarize_motion(rows, steps):
    by_scene = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["steps"] == steps:
            scene = row["cell"].rsplit("-seed", 1)[0]
            by_scene[scene][row["cell"]].append(row["modes"])
    scenes = sorted(by_scene)
    policies = list(POLICIES)
    flag_counts = np.zeros(len(policies), dtype=int)
    scene_rates = []
    eligible_boundaries = 0
    for scene in scenes:
        cell_rates = []
        for boundaries in by_scene[scene].values():
            flags = [[modes[policy]["flag"] for policy in policies] for modes in boundaries]
            counts = np.sum(flags, axis=0)
            flag_counts += counts
            eligible_boundaries += len(flags)
            cell_rates.append(100 * counts / len(flags))
        scene_rates.append(np.mean(cell_rates, axis=0))
    rates = np.array(scene_rates)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(scenes), size=(BOOTSTRAP_DRAWS, len(scenes)))
    contrasts = {}
    for candidate in policies[2:]:
        contrasts[candidate] = {}
        for baseline in policies[:2]:
            differences = rates[:, policies.index(candidate)] - rates[:, policies.index(baseline)]
            bootstrap_means = differences[indices].mean(axis=1)
            bounds = np.percentile(bootstrap_means, [2.5, 97.5])
            contrasts[candidate][baseline] = {
                "difference_pp": round(float(differences.mean()), 2),
                "pointwise_95pct_pp": (np.round(bounds, 2) + 0.0).tolist(),
            }
    return {
        "eligible_boundaries_per_policy": eligible_boundaries,
        "flags": dict(zip(policies, flag_counts.tolist())),
        "scene_weighted_contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="directory containing the pinned W6 evidence")
    args = parser.parse_args()
    observations = read_evidence(args.evidence, "frame-inspection.json")
    boundaries = read_evidence(args.evidence, "motion-boundaries.json")
    result = {
        str(steps): {
            "visibility": summarize_visibility(observations, steps),
            "motion": summarize_motion(boundaries, steps),
        }
        for steps in (4, 8)
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
