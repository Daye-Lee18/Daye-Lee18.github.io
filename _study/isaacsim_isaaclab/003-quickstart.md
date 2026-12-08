---
layout: study-note
kind: doc
title: "Quickstart"
description: "From a fresh checkout to a trained and replayed Cartpole, and the five commands the isaaclab CLI is built around."
category: IsaacSim
section: Getting Started
page_no: 3
importance: 3
date: 2026-12-05
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/quickstart
related: [Locomotion]
thumbnail: assets/img/study/isaaclab/thumbs/003-quickstart.svg
permalink: /study/isaacsim_isaaclab/003-quickstart/
---

## Key ideas

- Every command runs from the repo root through `uv run isaaclab <command>`.
- The CLI has five main commands: `train`, `play`, `zero_agent`, `random_agent` and `benchmark`. `list_envs` lists the registered tasks.
- Training output, including checkpoints, goes under `logs/`. RSL-RL writes TensorBoard logs to `logs/rsl_rl/`.

<aside class="sn-note" markdown="1">
**Checkpoint** — a saved copy of the network weights at some point in training, so you can replay or resume from it.
</aside>

- `play` replays a trained policy. `--checkpoint` accepts a file path, `latest`, `best` (falls back to latest) or `pretrained` for tasks that ship weights.
- Selection happens through command-line keys: `physics=<backend>`, `renderer=<backend>` for camera tasks, and `presets=<name>` for task-specific variants.
- `--rl_library` picks the learning library. `rsl_rl` is the default for most core tasks; `rl_games`, `skrl`, `sb3`, `rlinf` and `torchrl` need their own extra.

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/003-quickstart/fig1.svg' | relative_url }}" alt="train writes checkpoints to logs, play reads them back, tensorboard reads the same folder"></div>
  <figcaption><strong>Figure 1.</strong> The basic loop: <code>train</code> writes checkpoints and TensorBoard events into <code>logs/</code>; <code>play</code> and TensorBoard read from the same place.</figcaption>
</figure>

## Code & config

| Command | What it does |
| :--- | :--- |
| `train` | Trains a policy on a task |
| `play` | Replays a checkpoint with the viewer |
| `zero_agent` | Steps the task with all-zero actions (smoke test) |
| `random_agent` | Steps the task with random actions |
| `benchmark` | Measures runtime, startup, training or play speed |
| `list_envs --show_presets` | Lists tasks and their backend presets without launching anything |

## Connection to locomotion

### Robust quadruped locomotion
`zero_agent` is the fastest way to check a new rough-terrain or stair setup before a long run: if the robot falls through the floor or explodes with zero actions, the problem is in the scene or assets, not the policy.

`benchmark runtime` separates simulation speed from learning speed. That is useful when adding sensors such as height scanners, which can slow every step.

## Try it

```bash
uv run isaaclab train --task Isaac-Cartpole --num_envs 16 --viz newton_gl physics=newton_mjwarp
uv run isaaclab play --task Isaac-Cartpole --checkpoint latest
```

<p class="sn-opt"><code>--num_envs 16</code> run 16 copies in parallel · <code>--viz newton_gl</code> open the Newton viewer · <code>--checkpoint latest</code> load the newest saved weights</p>

```bash
uv run tensorboard --logdir logs/rsl_rl
```

<p class="sn-opt">Opens the learning curves (reward, episode length, losses) in the browser.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Where does each part run?**

**What:** during training, the physics step, the policy's forward pass (choosing actions) and the network update (backpropagation) all happen on the GPU, for every parallel environment at once. The CPU mainly launches work and writes logs.

**Why it matters:** raising `--num_envs` uses more GPU memory (VRAM) and usually more GPU time per step, but produces many more samples per second, up to the point where VRAM runs out.

**Here:** `nvidia-smi` shows both numbers: *GPU-Util* is how busy the GPU is, *Memory-Usage* is how much VRAM the run holds.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Where do checkpoints go after training?</summary>

Under `logs/`, for RSL-RL in `logs/rsl_rl/<experiment>/<run>/`.

</details>

<details class="study-answer" markdown="1">
<summary>2. Which command checks that a task loads and steps, without any policy?</summary>

`zero_agent`.

</details>

<details class="study-answer" markdown="1">
<summary>3. What does <code>--checkpoint best</code> do if no best model was recorded?</summary>

It falls back to `latest`.

</details>

<details class="study-answer" markdown="1">
<summary>4. How do you choose the physics backend for a run?</summary>

With `physics=<backend>`, for example `physics=newton_mjwarp`.

</details>

<details class="study-answer" markdown="1">
<summary>5. (Basics) <code>nvidia-smi</code> shows 30% GPU-Util and 95% Memory-Usage. Can you raise <code>--num_envs</code>?</summary>

Probably not much. VRAM is nearly full, so more environments will likely run out of memory even though the GPU is not fully busy.

</details>
