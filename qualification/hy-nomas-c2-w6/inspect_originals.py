"""Verify the original streams, prepare blind clips and compute per-turn RGB diagnostics."""
import argparse
import hashlib
import json
import os
import random
import secrets
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODES = ["full", "recent", "uniform", "recent_mix_uniform", "temporal_context"]
FRAME_IDS = [20, 42, 78, 125, 177, 212, 250, 286]


def inspect(cell, dest, salt, scenes):
    category = cell.name.rsplit("-seed", 1)[0]
    src = [cell / m / "original.mkv" for m in MODES]
    manifests = [json.loads((cell / m / "rank-0.json").read_text()) for m in MODES]
    meta = manifests[0]
    n, (h, w) = meta["frames"], meta["dimensions"]
    size = h * w * 3
    blind = dest / "blind" / cell.name
    blind.mkdir(parents=True, exist_ok=True)
    names = [hashlib.sha256(salt + f"{cell.name}/{m}".encode()).hexdigest()[:12] for m in MODES]
    previous, digests = [None] * len(src), [hashlib.sha256() for _ in src]
    motion = [[] for _ in src]
    distance = {f"{a}-vs-{b}": [] for a in MODES[2:] for b in MODES[:2]}
    first_difference = {}
    for m, path in zip(manifests, src):
        for key in ("inputs", "seed", "steps", "dimensions", "frames", "fps", "prompts", "camera", "budget"):
            assert m[key] == meta[key], (path, key)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-threads", "2", "-select_streams", "v:0", "-show_entries",
            "frame=best_effort_timestamp_time:stream=width,height,avg_frame_rate", "-of", "json", str(path),
        ]))
        pts = np.array([float(f["best_effort_timestamp_time"]) for f in probe["frames"]])
        assert len(pts) == n and abs(pts - np.arange(n) / 24).max() <= 0.00051
        stream = probe["streams"][0]
        assert (stream["height"], stream["width"], stream["avg_frame_rate"]) == (h, w, "24/1")
    sheets = [Image.new("RGB", (4*240, 2*164), "white") for _ in src]
    with ExitStack() as resources:
        readers = [resources.enter_context(subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(p), "-map", "0:v:0", "-filter_threads", "1",
            "-pix_fmt", "rgb24", "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-",
        ], stdout=subprocess.PIPE)) for p in src]
        for t in range(n):
            frames = []
            for i, reader in enumerate(readers):
                raw = reader.stdout.read(size)
                assert len(raw) == size, (t, len(raw))
                digests[i].update(raw)
                frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                if t in FRAME_IDS:
                    j = FRAME_IDS.index(t)
                    image = Image.fromarray(frame)
                    image.thumbnail((240, 144), Image.Resampling.LANCZOS)
                    x, y = (j % 4) * 240, (j // 4) * 164
                    sheets[i].paste(image, (x, y))
                    ImageDraw.Draw(sheets[i]).text((x+4,y+145), f"{names[i]}  f{t}  {t/24:.2f}s", fill="black")
                f16 = frame.astype(np.int16)
                frames.append(f16)
                if t:
                    motion[i].append(round(float(np.abs(f16 - previous[i]).mean()), 5))
                previous[i] = f16
            for i in range(1, len(src)):
                if MODES[i] not in first_difference and not np.array_equal(frames[0], frames[i]):
                    first_difference[MODES[i]] = t
            for i in range(2, 5):
                for j in range(2):
                    distance[f"{MODES[i]}-vs-{MODES[j]}"].append(round(float(np.abs(frames[i]-frames[j]).mean()), 5))
        assert all(r.stdout.read(1) == b"" and r.wait() == 0 for r in readers)
    for i, m in enumerate(manifests):
        assert digests[i].hexdigest() == m["rgb_sha256"]
        target = blind / (names[i] + ".mkv")
        if not target.exists():
            os.link(src[i], target)
        sheets[i].save(blind / (names[i] + ".png"))
    rows = [dict(clip_id=a, original=f"{a}.mkv", scene=category, cues=scenes[category]["cues"],
                 initial_cues=[None]*3, absent_in_middle=None, return_scores=[None]*3,
                 motion=None, timing=None, severe_failure=None, worst_frame=None, note=None) for a in names]
    for rater in (1, 2):
        order = rows[:]
        random.Random(hashlib.sha256(salt + f"{cell.name}/{rater}".encode()).digest()).shuffle(order)
        form = blind / f"reviewer-{rater}.jsonl"
        if not form.exists():
            form.write_text("".join(json.dumps(row) + "\n" for row in order))
    (dest/"keys").mkdir(exist_ok=True)
    (dest/"keys"/(cell.name+".json")).write_text(json.dumps(dict(zip(names, MODES)),indent=2)+"\n")
    stats = dict(cell=cell.name, original_rgb_roundtrip=True, pts_24fps=True, frames=n, native_full_vs_bounded={
        m["mode"]: {kind:sum(a["native_noise"][kind] != b["native_noise"][kind]
                             for a,b in zip(meta["turns"],m["turns"])) for kind in ("latent","commit")}
        for m in manifests[1:]}, matched_noise_turns=len(meta["inputs"]), first_rgb_difference_from_full=first_difference,
        motion_rgb_mae_per_frame=dict(zip(MODES, motion)), paired_rgb_mae_per_frame=distance,
        paired_rgb_mae_per_turn={k:np.array(v).reshape(6,-1).mean(axis=1).round(4).tolist() for k,v in distance.items()})
    summary = dest/"statistics"/(cell.name+".json")
    summary.parent.mkdir(exist_ok=True)
    tmp = summary.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats,indent=2)+"\n")
    tmp.replace(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    p = parser.parse_args().root
    dest = p / "review"
    dest.mkdir(exist_ok=True)
    salt = dest / "shuffle-salt"
    if not salt.exists():
        salt.write_text(secrets.token_hex(32))
        salt.chmod(0o600)
    scenes = json.loads((p/"scenes.json").read_text())
    complete = sorted((p/"results").glob("*/complete.json"))
    for done in complete:
        if not (dest/"statistics"/(done.parent.name+".json")).is_file():
            inspect(done.parent, dest, bytes.fromhex(salt.read_text()), scenes)
            print(done.parent.name, flush=True)
