"""Convert accepted tabletop recordings to OpenPI's local LeRobot v2.1 format."""

import argparse
from collections import Counter
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
from itertools import zip_longest
import json
from pathlib import Path
import random
import re
import tempfile

import av
from label_stack_subtasks import generate
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

from openpi.policies.xlerobot_policy import CAMERA_KEYS
from openpi.policies.xlerobot_policy import JOINT_NAMES

FPS = 15
SHAPE = (240, 424, 3)
TASK = "把桌面上的方块叠起来"


def read_episode(path, expected):
    meta = json.loads((path / "episode.json").read_text())
    manifest = json.loads((path / "manifest.json").read_text())
    n = meta["frames"]
    disturbance = manifest.get("disturbance", {})
    blocked = expected.get("outcome") == "blocked"
    skipped = disturbance.get("skipped", {})
    if blocked:
        valid_outcome = (
            not meta["success"]
            and disturbance.get("outcome") == "blocked"
            and bool(skipped)
            and meta["settled_layers"] + len(skipped) == meta["initial_blocks"]
        )
    else:
        valid_outcome = meta["success"] and meta["initial_blocks"] == meta["settled_layers"]
    if (
        not valid_outcome
        or not meta["home"]["success"]
        or not 2 <= meta["initial_blocks"] <= 4
        or meta["initial_blocks"] != expected["blocks"]
        or n != expected["frames"]
        or not all(layer["success"] for layer in manifest["layers"])
        or "resumed_from" in manifest
    ):
        raise ValueError(f"Episode failed acceptance or did not start from an empty site: {path}")
    if (
        meta["fps"] != FPS
        or tuple(meta["joint_names"]) != JOINT_NAMES
        or meta["task"] != TASK
        or meta["joint_units"] != "radians"
        or meta["action_type"] != "absolute_joint_position_target"
        or meta["observation_timing"] != "immediately_before_action"
        or set(meta["camera_videos"]) != set(CAMERA_KEYS)
    ):
        raise ValueError(f"Unexpected observation/action schema: {path}")
    with np.load(path / "trajectory.npz", allow_pickle=False) as trajectory:
        state = trajectory["observation_state"]
        action = trajectory["action"]
        timestamps = trajectory["timestamp"]
        if (
            state.shape != (n, len(JOINT_NAMES))
            or action.shape != state.shape
            or state.dtype != np.float32
            or action.dtype != np.float32
            or not np.isfinite(state).all()
            or not np.isfinite(action).all()
            or timestamps.shape != (n,)
            or not np.allclose(timestamps, np.arange(n) / FPS, atol=1e-7)
            or trajectory["phase"][-1] != "home"
        ):
            raise ValueError(f"Invalid trajectory arrays, timestamps or home phase: {path}")
    return meta, state, action, timestamps


DEFAULT_REPO = "local/xlerobot_tabletop_stack"
HOLDOUT_PER_GROUP = 25


def holdout_group(entry):
    return "recovery" if entry.get("scenario") else "ordinary"


def frozen_holdout(entries, path):
    """Reserve complete scene seeds once, even if collection order or dataset size changes."""
    if not path.exists():
        counts = Counter(entry["seed"] for _, entry in entries)
        strata = {"ordinary": defaultdict(list), "recovery": defaultdict(list)}
        for _, entry in entries:
            seed = entry["seed"]
            if counts[seed] == 1:
                strata[holdout_group(entry)][str(entry.get("scenario") or entry["blocks"])].append(seed)

        rng = random.Random(0)
        selected = {}
        for group, buckets in strata.items():
            pools = [sorted(buckets[k]) for k in sorted(buckets)]
            rng.shuffle(pools)
            for pool in pools:
                rng.shuffle(pool)
            interleaved = (seed for row in zip_longest(*pools) for seed in row if seed is not None)
            selected[group] = list(islice(interleaved, HOLDOUT_PER_GROUP))
            if len(selected[group]) < HOLDOUT_PER_GROUP:
                raise ValueError(f"Need {HOLDOUT_PER_GROUP} distinct {group} scenes to prepare the open-loop split.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
            tmp = Path(f.name)
            json.dump(selected, f, indent=2)
            f.write("\n")
        try:
            path.hardlink_to(tmp)
        except FileExistsError:
            pass  # Another exporter published the manifest first.
        finally:
            tmp.unlink(missing_ok=True)

    selected = json.loads(path.read_text())
    if (
        set(selected) != {"ordinary", "recovery"}
        or any(len(v) != HOLDOUT_PER_GROUP for v in selected.values())
        or len(set(selected["ordinary"] + selected["recovery"])) != 2 * HOLDOUT_PER_GROUP
    ):
        raise ValueError(f"Invalid open-loop split manifest: {path}")
    return {seed: group for group, seeds in selected.items() for seed in seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collections", nargs="+", type=Path, help="Dataset directories containing dataset.json")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument(
        "--split",
        choices=("train", "open-loop", "prepare"),
        help="The production dataset defaults to train. Open-loop writes a separate dataset. "
        "Prepare freezes the seed list without converting videos.",
    )
    parser.add_argument("--limit", type=int, help="Maximum episodes to export per collection.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if not re.fullmatch(r"local/[a-z][a-z0-9_]*", args.repo_id):
        parser.error("Use a local/name dataset ID")
    if args.repo_id == DEFAULT_REPO + "_open_loop":
        parser.error("Use --split open-loop with the training repo ID to create the held-out dataset.")
    split = args.split or ("train" if args.repo_id == DEFAULT_REPO else None)
    if split and args.limit is not None:
        parser.error("For a limited preview, use a separate --repo-id and omit --split.")
    repo_id = args.repo_id + "_open_loop" if split == "open-loop" else args.repo_id
    output = (HF_LEROBOT_HOME / repo_id).resolve()
    if split != "prepare" and output.exists():
        parser.error(f"Dataset already exists: {output}")
    entries, sources = [], set()
    for directory in args.collections:
        collection = directory.resolve(strict=True)
        data = json.loads((collection / "dataset.json").read_text())
        for entry in data["episodes"][: args.limit]:
            path = (collection / entry["path"]).resolve(strict=True)
            if not path.is_relative_to(collection):
                raise ValueError(f"Episode path escaped the collection: {path}")
            if path in sources:
                raise ValueError(f"Duplicate source trajectory: {path}")
            sources.add(path)
            entries.append((path, entry))
    if not entries:
        parser.error("No accepted episodes were indexed")

    if split:
        manifest = (HF_LEROBOT_HOME / args.repo_id).with_suffix(".open_loop.json")
        held_out = frozen_holdout(entries, manifest)
        if split == "train":
            entries = [(p, e) for p, e in entries if e["seed"] not in held_out]
            if not entries:
                parser.error("No training episodes remain after reserving the open-loop split.")
        else:
            entries = [(p, e) for p, e in entries if held_out.get(e["seed"]) == holdout_group(e)]
            if Counter(e["seed"] for _, e in entries) != Counter(held_out.keys()):
                parser.error(f"The collections must contain exactly one match for each held-out episode in {manifest}.")
        if split == "prepare":
            print(f"Reserved {len(entries)} open-loop episodes in {manifest}", flush=True)
            return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stack-export-") as stage:
        staging = Path(stage) / "dataset"
        export(repo_id, staging, entries)
        generate(staging, staging / "meta/subtasks.jsonl")
        staging.rename(output)
    print(output, flush=True)


def export(repo_id, output, entries):
    vector = {"dtype": "float32", "shape": (len(JOINT_NAMES),), "names": list(JOINT_NAMES)}
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output,
        fps=FPS,
        robot_type="xlerobot_sim",
        features={
            "observation.state": vector,
            "action": vector,
            **{
                f"observation.images.{camera}": {
                    "dtype": "image",
                    "shape": SHAPE,
                    "names": ["height", "width", "channel"],
                }
                for camera in CAMERA_KEYS
            },
        },
        use_videos=False,
        image_writer_threads=4,
    )
    provenances = []
    try:
        for path, entry in entries:
            meta, state, action, timestamps = read_episode(path, entry)
            with ExitStack() as opened:
                cameras = {}
                for key, name in meta["camera_videos"].items():
                    video = (path / name).resolve(strict=True)
                    if not video.is_relative_to(path):
                        raise ValueError(f"Camera path escaped the episode: {video}")
                    decoder = opened.enter_context(av.open(str(video)))
                    cameras[key] = iter(decoder.decode(video=0))
                for i, timestamp in enumerate(timestamps):
                    images = {}
                    for key, stream in cameras.items():
                        frame = next(stream, None)
                        if (
                            frame is None
                            or frame.pts is None
                            or abs(float(frame.pts * frame.time_base) - timestamp) > 1e-4
                        ):
                            raise ValueError(f"{path}: missing or misaligned {key} frame {i}")
                        pixels = frame.to_ndarray(format="rgb24")
                        if pixels.shape != SHAPE or np.ptp(pixels) < 10:
                            raise ValueError(f"{path}: malformed or blank {key} frame {i}")
                        images[f"observation.images.{key}"] = pixels
                    dataset.add_frame(
                        {
                            "task": TASK,
                            "observation.state": state[i],
                            "action": action[i],
                            **images,
                        }
                    )
                if any(next(stream, None) is not None for stream in cameras.values()):
                    raise ValueError(f"{path}: an image sequence is longer than the trajectory")
            dataset.save_episode()
            provenances.append({**entry, "source": str(path), "domain_randomization": meta["domain_randomization"]})
            print(f"Exported {path.name}: {len(timestamps)} aligned steps", flush=True)
    finally:
        dataset.stop_image_writer()
    (output / "meta" / "collection.json").write_text(
        json.dumps(
            {
                "episodes": provenances,
                "task": TASK,
                "joint_units": "radians",
                "observation_timing": "pre_action",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
