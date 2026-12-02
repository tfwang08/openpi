# Train and serve hierarchical π0.5

The stacking experiment uses `pi05_xlerobot_subtasks_rtc` for training and evaluation. It starts from the official π0.5 base weights. It implements the two conditional predictions in Figure 3 and Section IV of the [π0.5 paper](https://arxiv.org/html/2504.16054v1#S4). The camera encoder and language backbone are shared. The planner generates the next subtask from the current images and the overall instruction. The flow expert sees image features, subtask text and normalized proprioception. It receives a fresh context without the overall instruction.

## Prepare supervision

The RTC preset reads the existing 12-joint LeRobot recordings. It converts each target to two 10D actions in left/right order. Each contains displacement in metres along the robot base axes, the first two columns of the relative rotation matrix (column by column), and absolute jaw position in radians. All steps use the measured fixed-jaw tip pose at the chunk anchor. Relative rotation is target rotation times anchor rotation transposed. State remains 12 measured joint values. Run the statistics command below for the new action representation before training a fresh checkpoint. Add `meta/subtasks.jsonl` to the dataset. Include one record per contiguous interval, ordered within each episode. The first frame is inclusive and the end frame is exclusive.

```json
{"episode_index":0,"start_frame":0,"end_frame":120,"instruction":"Stack all the blocks on the table into one tower.","subtask":"Pick up the purple block with the right gripper."}
```

Cover each frame exactly once. The optional `instruction` must be consistent throughout an episode. Omit it to use the dataset task. The loader excludes actions after a subtask or episode boundary from flow attention and supervision. For FAST targets it holds the last valid action through the end of the chunk.

For ordinary XLeRobot tabletop recordings converted with the provenance-preserving exporter, run the labeler on the dataset directory. It matches recorded phase, arm and block identity with the scene generator’s color palette. It writes a metadata sidecar and refuses to replace different annotations. Use `--output` to preview a revision. The recovery labeler uses the recorded arm and block for each attempt, including a hand switch or a second placement at the same level after a collapse. Frames marked `"train":false` are excluded from both objectives. Neighboring chunks stop at the boundary. A physically blocked episode can teach the robot to leave an unreachable block. Human or offline video annotations can use the same interval format. Review frames against the annotation boundaries before training.

```bash
# Reserve 25 ordinary and 25 recovery episodes. Either export reuses the same manifest.
python scripts/convert_xlerobot_stacks.py "$ORDINARY_COLLECTION" "$RECOVERY_COLLECTION" --split train
python scripts/convert_xlerobot_stacks.py "$ORDINARY_COLLECTION" "$RECOVERY_COLLECTION" --split open-loop
# For an already converted dataset, add or verify the sidecar independently.
python scripts/label_stack_subtasks.py "$HF_LEROBOT_HOME/local/xlerobot_tabletop_stack"
python scripts/compute_norm_stats.py --config-name pi05_xlerobot_subtasks_rtc
python scripts/train.py pi05_xlerobot_subtasks_rtc --exp-name xlerobot-rtc
```

The training dataset is `local/xlerobot_tabletop_stack`. Its normalization statistics use training frames only. Open-loop evaluation uses `local/xlerobot_tabletop_stack_open_loop`. Entire scenes are held out by seed, with ordinary episodes sampled across block counts and recovery episodes across disturbance types. The first split writes the seed list alongside the training dataset in `xlerobot_tabletop_stack.open_loop.json`. Keep this file when adding episodes or re-exporting. Use `--split prepare` to freeze the list before converting videos.

The preset reads base parameters from `weights/pi05_base/params`. On GB10 run Python commands with the project's `./run-policy-python` launcher and set `HF_LEROBOT_HOME` to the exported dataset collection root. PyTorch training uses the repository's usual patched Transformers installation and PyTorch checkpoint conversion.

For a live raw collection, running the labeler on its directory writes `subtasks.jsonl` beside each trajectory. Add `--follow-until 500` to include new accepted episodes. Existing videos and robot trajectories are read-only. The converter re-indexes the sidecars when combining collections.

## Objectives and inference

The preset combines causal next-token cross-entropy on subtask text, auxiliary cross-entropy on FAST actions, and flow matching with coefficient 10. Cross-entropy is averaged over non-padding tokens separately for each AR target. No auxiliary action token is exposed to the continuous action expert. FAST action tokens supervise the shared backbone during joint training. Gradients from the flow loss also reach the shared backbone. The full preset uses the official `physical-intelligence/fast` tokenizer for training. Use `--model.fast-processor-path /path/to/tokenizer` for a local copy. The decoder uses the existing tied language embedding table, so the base parameter tree loads directly.

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_xlerobot_subtasks_rtc \
  --policy.dir checkpoints/pi05_xlerobot_subtasks_rtc/xlerobot-rtc/STEP
```

Replace `STEP` with the saved checkpoint step. Supply `images` with `head_rgb`, `left_wrist`, and `right_wrist`, the 12 joint readings in `state`, and the overall `prompt`. Each `infer` call decodes one subtask greedily and returns its text in `subtask` alongside the continuous `actions` chunk. The client decides how many actions to execute before requesting a fresh observation. There is no shared plan cache between clients. The public policy reports an error for an empty or unterminated subtask. Simulated block identities, phase, layer and material are used only by the offline labeler.

This implements hierarchical robot post-training and inference. The authors’ heterogeneous pretraining corpus, high-level annotations and private deployment weights are outside this release.

## Real-time chunking on XLeRobot

Use `pi05_xlerobot_subtasks_rtc` to fine-tune with simulated control delay. It uses the same split and subtask/FAST supervision as the baseline. Sample a delay uniformly from zero through six ticks, capped to leave one valid action before the subtask boundary. Supply clean demonstration actions at noise time zero for the prefix. Only valid suffix actions contribute to the flow loss. Six ticks span 0.4 s at 15 Hz. Tune this initial setting using measured end-to-end latency. The preset adds no parameters. For PyTorch, use the fork's updated Transformers replacement from the repository setup instructions.

For open-loop evaluation, start the checkpoint server above and run the following command in a second terminal. It replays the held-out episodes at the recorded control rate with the same RTC broker used for robot control. Each episode reports how many ticks used a confirmed RTC continuation and how often the active subtask matched the annotation on scorable frames. The policy receives camera images, joint state, the overall prompt and its own queued commands. Scoring labels and demonstrated commands stay on the evaluator. Physical stacking success requires a separate closed-loop rollout.

```sh
python scripts/eval_xlerobot_rtc.py --port 8000
```

Serve each checkpoint with its training configuration. The RTC stacking preset requires an explicit episode start or queued actions on every request. The broker handles both automatically. The original `pi05_xlerobot_subtasks` configuration remains available for older checkpoints.

On the robot client, install the fork's `packages/openpi-client` and wrap its websocket policy once per control loop. The first call obtains the initial chunk. On subsequent calls the broker starts a background request after the execution stride, using the latest observation and the remaining absolute joint commands. The server uses forward kinematics to re-encode those commands relative to the new TCP poses and applies checkpoint normalization. It converts predicted poses to joint commands with bounded five-joint IK. Unreachable poses are approximated. The gripper targets stay absolute. The broker discards ticks executed while the reply was in flight. If the buffer empties first, the next tick waits for a command. Measure end-to-end inference latency and choose the delay and execution stride in controller ticks.

```python
from openpi_client.rtc_chunk_broker import RTCChunkBroker
from openpi_client.websocket_client_policy import WebsocketClientPolicy

with RTCChunkBroker(WebsocketClientPolicy("localhost", 8000), execution_steps=8, delay_steps=3) as policy:
    # Called by the controller once per tick at the dataset's 15 Hz.
    def control_tick(observation):
        return policy.infer(observation)["actions"]

    run_control_loop(control_tick)  # Supply the simulator or robot control loop.
    policy.reset()  # Discard remaining commands before another episode.
```

The action expert consumes continuous commands. The language backbone also learns autoregressive FAST action tokens during training. These tokens are not decoded for execution by this hierarchical policy. The pure AR model in OpenPI is π0-FAST.

See [inference-time RTC](https://www.pi.website/research/real_time_chunking), [training-time RTC](https://arxiv.org/abs/2512.05964), [FAST action tokenization](https://www.pi.website/research/fast).
