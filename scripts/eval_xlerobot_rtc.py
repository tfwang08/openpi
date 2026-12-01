"""Replay held-out observations through the same RTC client used for closed-loop control."""

import argparse
import json
import time

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from openpi_client.rtc_chunk_broker import RTCChunkBroker
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from openpi.policies.xlerobot_policy import CAMERA_KEYS
from openpi.training.subtasks import SubtaskAnnotations

HOLDOUT = "local/xlerobot_tabletop_stack_open_loop"


def evaluate_episode(dataset, annotations, broker, episode):
    start = int(dataset.episode_data_index["from"][episode])
    end = int(dataset.episode_data_index["to"][episode])
    excluded = annotations.excluded.get(episode, [])
    correct = scored = rtc_ticks = 0
    broker.reset()
    for index in range(start, end):
        tick_start = time.monotonic()
        row = dataset[index]
        frame = int(row["frame_index"])
        if int(row["episode_index"]) != episode or frame != index - start:
            raise ValueError("Replay frame does not match its episode index.")
        obs = {
            "images": {k: np.asarray(row[f"observation.images.{k}"]) for k in CAMERA_KEYS},
            "state": np.asarray(row["observation.state"]),
            "prompt": annotations.instructions[episode] or row["task"],
        }
        result = broker.infer(obs)
        rtc_ticks += int(result.get("rtc_applied") is True)
        if not any(first <= frame < last for first, last in excluded):
            correct += int(result["subtask"] == annotations(row)["subtask"])
            scored += 1
        if index + 1 < end:
            time.sleep(max(0, 1 / dataset.fps - (time.monotonic() - tick_start)))
    if not rtc_ticks:
        raise RuntimeError(f"Episode {episode} did not consume any RTC continuation.")
    return {
        "episode": episode,
        "ticks": end - start,
        "rtc_ticks": rtc_ticks,
        "subtask_matches": correct,
        "scored_ticks": scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--execution-steps", type=int, default=8)
    parser.add_argument("--delay-steps", type=int, default=3)
    args = parser.parse_args()
    if args.delay_steps < 1:
        parser.error("RTC evaluation requires a positive delay in control ticks.")
    root = HF_LEROBOT_HOME / HOLDOUT
    if not (root / "meta/subtasks.jsonl").is_file():
        parser.error(f"Export the open-loop split first. Expected {root}/meta/subtasks.jsonl")
    dataset = LeRobotDataset(HOLDOUT, root=root)
    annotations = SubtaskAnnotations(root / "meta/subtasks.jsonl", dataset.meta.episodes, horizon=1)
    policy = WebsocketClientPolicy(args.host, args.port)
    if not policy.get_server_metadata().get("rtc_required"):
        parser.error("Evaluation requires the RTC-trained policy server.")
    with RTCChunkBroker(policy, execution_steps=args.execution_steps, delay_steps=args.delay_steps) as broker:
        for episode in sorted(dataset.meta.episodes):
            print(json.dumps(evaluate_episode(dataset, annotations, broker, episode)), flush=True)


if __name__ == "__main__":
    main()
