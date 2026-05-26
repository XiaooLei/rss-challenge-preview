# RSS 2026 Post-Training Challenge Notes

Workshop homepage: <https://posttraining-for-robotics.github.io/>

Baseline repository: <https://github.com/posttraining-for-robotics/openpi-baseline>

Deployment protocol: <https://github.com/posttraining-for-robotics/policy_deployment>

Dataset: <https://huggingface.co/datasets/Posttraining-RFM-RSS2026/Challenge-phase1-dataset>

## Problem Setting

The RSS workshop challenge evaluates policies on real-robot bimanual YAM tasks. Phase 1 is offline training on the released dataset, followed by organizer-side benchmark evaluation. We do not have a YAM robot locally; our lab hardware is dual-arm ALOHA.

This means local development should focus on:

- matching the official YAM state/action/camera convention;
- robust offline training and model selection;
- avoiding policies that fail because of interface, action scale, gripper, or left/right-arm convention errors;
- using official real-robot evaluation as the only true success-rate measurement.

The public deployment protocol expects a policy server that receives:

```python
{
    "images": {
        "cam_high": ...,
        "cam_left_wrist": ...,
        "cam_right_wrist": ...,
    },
    "state": np.ndarray,  # shape (14,)
    "prompt": "...",     # optional language instruction
}
```

and returns:

```python
{
    "actions": np.ndarray,  # shape (action_horizon, 14)
}
```

The 14-dim YAM layout is:

```text
[0:6]   left arm joints
[6]     left gripper, normalized [0, 1]
[7:13]  right arm joints
[13]    right gripper, normalized [0, 1]
```

## Tasks

Phase 1 currently contains three tasks:

- `insert-mouse-battery`
- `seal-water-bottle-cap`
- `tower-of-hanoi-game`

The official `openpi-baseline` configs are:

- `pi05_insert-mouse-battery`
- `pi05_seal-water-bottle-cap`
- `pi05_tower-of-hanoi-game`

These use `DualYamDataConfig`, `prompt_from_task=True`, and initialize from `pi05_base`.

## Baseline Strategy

We should maintain two tracks.

### Track A: MolmoAct2-BimanualYAM

Primary competitive direction.

Reasons:

- MolmoAct2 appears stronger than pi05 in public reports.
- There is a YAM-specific checkpoint: `allenai/MolmoAct2-BimanualYAM`.
- The checkpoint is trained for bimanual YAM-like 14-dim control, which matches the challenge embodiment better than ALOHA checkpoints.

Main work:

- build a wrapper from the RSS WebSocket/msgpack protocol to MolmoAct2 inference;
- verify camera mapping:
  - `cam_high` -> top camera
  - `cam_left_wrist` -> left wrist camera
  - `cam_right_wrist` -> right wrist camera
- verify action convention:
  - absolute vs delta action;
  - gripper direction and range;
  - left/right arm order;
  - radians vs degrees;
- evaluate zero-shot before fine-tuning;
- if zero-shot conventions are correct, fine-tune on challenge data.

### Track B: Official pi05 Baseline

Required sanity baseline and fallback.

Reasons:

- It is the organizer-provided baseline path.
- It matches the official data loader and YAM transform.
- It helps debug dataset paths, norm stats, and deployment conventions.

Use:

```bash
cd openpi-baseline
bash train.sh pi05_insert-mouse-battery
bash train.sh pi05_seal-water-bottle-cap
bash train.sh pi05_tower-of-hanoi-game
```

If full fine-tuning is too expensive, create LoRA variants of these same challenge configs instead of switching to ALOHA checkpoints.

### ALOHA Checkpoints

Do not use ALOHA checkpoints as the primary competition baseline. Our local hardware is ALOHA, but the challenge evaluation target is YAM. ALOHA can still help with internal engineering practice, but ALOHA-trained policies are likely to need embodiment adaptation before they are useful for this benchmark.

## Instruction / Language Conditioning

The deployment protocol includes an optional `prompt`, and official openpi challenge configs use `prompt_from_task=True`.

Interpretation:

- Single-task policies probably do not require strong language understanding; prompt mostly acts as a fixed task label.
- Multi-task policies should use the prompt seriously, because the same policy must distinguish tasks.
- Current public materials do not imply broad open-ended language generalization, but the policy should support task instruction input.

## Dataset Notes

The dataset is LeRobot v2.1 style: each task/subset is a self-contained dataset with parquet trajectories and MP4 camera streams.

Subsets:

- `expert-data`: human teleoperation demonstrations.
- `failure-data`: baseline-policy failed rollouts.
- `success-and-hil-data`: baseline success rollouts, including human-in-the-loop interventions.

Downloaded locally so far:

```text
data/Challenge-phase1-dataset-meta
data/Challenge-phase1-dataset-parquet
reports/video_samples
reports/video_contact_sheets
reports/frame_viewer
reports/trajectory_inspection
reports/challenge_report
```

The local parquet copy contains 3209 episodes and is about 938 MB. It does not include videos.

The current local data preview page is:

```text
reports/challenge_report/index.html
```

It embeds an interactive sampled-trajectory player for expert, failure, and success/HIL episodes. Team members should use this page only for data inspection.

The raw MP4 samples under `reports/video_samples/` are intentionally ignored by git.

Overall dataset size from README:

| Task | Subset | Episodes | Frames | Hours |
|---|---:|---:|---:|---:|
| insert-mouse-battery | expert | 831 | 2,085,520 | 9.65 |
| insert-mouse-battery | failure | 125 | 314,899 | 1.46 |
| insert-mouse-battery | success/HIL | 164 | 692,068 | 3.20 |
| seal-water-bottle-cap | expert | 379 | 2,036,650 | 9.43 |
| seal-water-bottle-cap | failure | 91 | 311,081 | 1.44 |
| seal-water-bottle-cap | success/HIL | 112 | 750,019 | 3.47 |
| tower-of-hanoi-game | expert | 1004 | 2,143,353 | 9.92 |
| tower-of-hanoi-game | failure | 296 | 576,824 | 2.67 |
| tower-of-hanoi-game | success/HIL | 207 | 572,616 | 2.65 |

Total: 3209 episodes, 8,635,032 frames, about 39.9 hours.

Important observations from parquet inspection:

- `subtask` is currently `TODO` everywhere, so it is not usable as a progress/stage label.
- `expert-data` is all `teleop`.
- `success-and-hil-data` contains substantial `inference` and `teleop` segments.
- `failure-data` is not a clean "all bad action" source; it may contain `restore`, `align`, `pre_teleop`, and some `teleop`.
- State/action distributions differ across subsets, so a naive success/failure classifier may learn source or observation priors instead of action quality.

HIL counts from local parquet:

```text
insert-mouse-battery success/HIL:
  inference frames: 421,865
  teleop frames:    270,203
  mixed episodes:   128 / 164

seal-water-bottle-cap success/HIL:
  inference frames: 636,136
  teleop frames:    109,303
  mixed episodes:   56 / 112

tower-of-hanoi-game success/HIL:
  inference frames: 390,294
  teleop frames:    170,598
  mixed episodes:   117 / 207
```

The HIL data is a valuable source of preference/correction signal, but it is usually not a strict same-observation pair of bad and good action. It gives nearby phase/segment-level information:

```text
baseline inference before takeover -> likely weaker action
human teleop after takeover        -> correction/recovery action
```

Do not train action chunks that straddle `inference -> teleop` boundaries without filtering. The dataset README notes a possible discontinuity at takeover, and local stats show visible jumps.

## No-Robot Evaluation Plan

Without a local YAM robot or simulator with full task physics, we cannot measure true closed-loop success rate.

We should use several offline proxies instead.

### 0. Trajectory Visualization

Before training Q_offline or using failure/HIL labels, inspect representative trajectories.

Current helper:

```bash
/home/user/miniconda3/envs/molmoact2-py312/bin/python scripts/visualize_trajectories.py \
  --subset success-and-hil-data \
  --select mixed \
  --limit 2
```

This writes PNG plots and an HTML index to:

```text
reports/trajectory_inspection/index.html
```

Each plot includes:

- `commander_state` timeline;
- left/right arm state and action curves;
- gripper state/action curves;
- mean/max `abs(action - state)`;
- gripper command deltas;
- colored mode backgrounds for `inference`, `teleop`, `pre_teleop`, `restore`, and `align`.

Use these plots to decide which segments are valid positives, weak negatives, or boundary windows that should be filtered.

To sample a small set of videos and build a local gallery:

```bash
/home/user/miniconda3/envs/molmoact2-py312/bin/python scripts/sample_videos.py \
  --subsets success-and-hil-data \
  --per-subset 1
```

This writes:

```text
reports/video_samples/index.html
```

Current sample size: one mixed success/HIL episode per task, with all three cameras, for a total of 9 MP4 files.

To convert sampled videos into compact image contact sheets:

```bash
/home/user/miniconda3/envs/molmoact2-py312/bin/python scripts/make_video_contact_sheets.py \
  --frames-per-camera 10 \
  --frame-width 176
```

This writes:

```text
reports/video_contact_sheets/index.html
```

The current contact sheets are about 560 KB total, compared with about 167 MB for the raw sampled MP4 files.

To build the interactive frame assets used by the main report:

```bash
/home/user/miniconda3/envs/molmoact2-py312/bin/python scripts/make_interactive_frame_viewer.py \
  --frames-per-camera 80 \
  --frame-width 320 \
  --quality 70
```

This writes frame assets and a manifest under:

```text
reports/frame_viewer/
```

The current embedded frame player uses 64 slices per camera and is about 17 MB for nine sampled episodes: one expert, one failure, and one success/HIL episode per task. The corresponding raw MP4 files are about 597 MB and should not be committed.

### 1. Protocol and Convention Check

Goal: catch fatal interface errors.

Check:

- output shape is `(H, 14)`;
- left/right arm order is correct;
- gripper values are normalized `[0, 1]`;
- action is absolute if expected;
- joints are radians;
- action chunks are smooth and non-constant.

Use the public `policy_deployment` sim/compare utilities where possible. Treat this as a convention check, not as a true task success evaluation.

### 2. Held-Out Action Prediction

Split by episode:

```text
train episodes
validation episodes
final held-out episodes
```

For held-out samples:

```text
policy(obs_t, task) -> predicted_action_t:t+H
```

Compare against recorded future action chunk:

- action L1/L2;
- endpoint error;
- arm-only error;
- gripper error;
- gripper timing;
- per-dim max error.

This measures imitation quality on unseen trajectories. It does not guarantee task success.

### 3. Teacher-Forced Sequence Evaluation

Run the policy along a recorded held-out episode, but always feed dataset observations rather than policy-generated observations.

This tests:

- temporal consistency;
- memory policy behavior under real trajectory histories;
- whether errors grow in later task phases.

It is still not closed-loop evaluation.

### 4. Q_offline / Action-Quality Scorer

We can train an offline scorer:

```python
Q_offline(obs_t, action_chunk, task) -> score
```

This should be interpreted as:

```text
How compatible is this action chunk with the current observation and task,
relative to expert/success/HIL/corrupted actions in the dataset?
```

It is not a true environment Q-function, because we cannot evaluate:

```text
env.step(action) -> next_obs -> real progress
```

Recommended first version:

- inputs: `state_t`, `action_chunk`, `task_id`;
- later add frozen image embeddings from MolmoAct2/DINO/CLIP/SigLIP;
- train with pairwise/ranking loss instead of plain source classification.

Positive action sources:

- expert teleop action chunks;
- stable teleop correction chunks from success/HIL;
- pure autonomous success inference chunks.

Negative or contrastive action sources:

- same-task wrong-timestep action chunks;
- wrong-task action chunks;
- no-op/constant action;
- gripper timing shifted action;
- left/right-swapped action;
- sign/scale corrupted action;
- failure late-stage inference chunks, used carefully.

Avoid training only:

```text
expert/success obs-action = positive
failure obs-action = negative
```

because that can produce an observation/source classifier rather than an action-quality model.

Preferred training form:

```text
Q(obs, recorded_good_action) > Q(obs, synthetic_or_mismatched_bad_action)
```

This creates same-observation contrastive pairs even when the dataset does not contain true same-observation success/failure pairs.

For policy evaluation, prefer normalized or margin scores:

```text
Q_margin(policy) =
  Q(obs, policy_action) - mean_j Q(obs, negative_action_j)
```

or:

```text
Q_norm(policy) =
  (Q(obs, policy_action) - mean Q(obs, negatives))
  /
  (Q(obs, recorded_action) - mean Q(obs, negatives))
```

This reduces observation-prior effects.

### Validating Q_offline

Q_offline should not be trusted unless it passes sanity checks:

- Action-conditioned Q beats an obs-only baseline.
- For the same held-out observation, recorded action scores above corrupted/wrong-timestep/random actions.
- Q is action-sensitive: scores change when only the action changes.
- HIL validation: stable teleop correction segments score higher than nearby baseline/pre-takeover segments, after filtering boundary discontinuities.
- Matched-state validation: success/expert-like actions score higher than failure-like actions for visually/state-similar samples.
- Q ranking roughly agrees with held-out action error and human review of action plots/videos.

Even if all checks pass, Q_offline remains an offline model-selection proxy, not a true success-rate metric.

## Memory-Based Policies

Memory is worth testing, but start with lightweight forms.

Recommended order:

1. Server-side execution memory:
   - current action chunk;
   - last observation;
   - last actions;
   - gripper hysteresis;
   - chunk stitching;
   - estimated stage.
2. Retrieval memory:
   - retrieve nearest expert/success states or embeddings;
   - use retrieved future action chunks as prior, fallback, or reranking candidate.
3. Learned temporal/recurrent policy:
   - only after wrappers, offline metrics, and Q_offline validation are stable.

For memory evaluation, compare:

```text
correct history > no history > shuffled history
```

If shuffled history performs as well as correct history, the model is not using temporal information in a meaningful way.

## Immediate TODO

- Build an RSS WebSocket wrapper for MolmoAct2-BimanualYAM.
- Run MolmoAct2 zero-shot on held-out dataset observations and compute action metrics.
- Run or configure official `pi05` baseline as sanity comparison.
- Implement episode-level train/val/test splits.
- Expand trajectory inspection scripts:
  - commander_state timelines;
  - state/action curves;
  - gripper curves;
  - HIL boundary windows;
  - action-state tracking error;
  - source distribution comparisons.
- Download a small number of representative MP4 videos for qualitative review.
- Expand `reports/challenge_report/index.html` with expert/failure samples after review.
- Prototype `Q_offline` using only state/action/task first.
- Validate Q_offline against obs-only and corrupted-action baselines before using it to rank policies.
