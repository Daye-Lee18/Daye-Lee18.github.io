---
layout: study-note
kind: doc
title: "Tutorial 3. Understand the task + Scene and control"
description: "How the vial-placing task is assembled: one env config, a 4096-copy scene, 120 Hz physics stepped four times per 30 Hz policy action, and relative joint-position control with no scripted grasp."
category: IsaacSim
section: Tutorial
page_no: 6
importance: 6
date: 2026-12-08
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#3-understand-the-task
related: [Locomotion, Sim-to-real]
thumbnail: assets/img/study/isaaclab/thumbs/006-tutorial-3-understand-the-task-scene-and-control.svg
permalink: /study/isaacsim_isaaclab/006-tutorial-3-understand-the-task-scene-and-control/
---

## Key ideas

- `SO101VialEnvCfg` inherits from `ManagerBasedRLEnvCfg` and bundles a **scene config** with the action, observation, event, reward and termination configs.
- The scene config `SO101SceneCfg` uses `num_envs=4096`, `env_spacing=0.9` (metres between neighbouring environments) and `replicate_physics=True` (the same physics scene is cloned, which makes creation fast).
- **Timing:** physics runs at 120 Hz (`sim.dt = 1/120` s) with a decimation of 4, so the policy runs at 30 Hz.
- **Episode length:** 20 s by default, 30 s with the `sim2real` preset. `is_finite_horizon=False` means running out of time is treated as a *truncation*, not a failure.
- **Scene contents:** a fixed-base SO-101 arm (`SO101_CFG`, with identified actuator dynamics and limits), a free 20 g vial, a four-hole rack, a desk, contact sensors on both jaws and on the vial, and lights.
- **Action:** 6-D **relative joint-position control**. At every physics step, the joint target is the **measured current position plus the scaled action**.
- **No scripted grasp.** The vial is never attached to the gripper and its pose is never overwritten after a reset. Grasping, carrying, inserting and releasing all happen through contact physics alone.

<aside class="sn-note" markdown="1">
**Decimation and control rate** — physics must be integrated in small steps (1/120 s) to stay stable, but the network does not need to be queried that often. With decimation 4 the same action is held for four physics steps, so one policy step lasts $4 \times \tfrac{1}{120}\,\text{s} \approx 0.0333$ s and a 20 s episode is 600 policy steps.
</aside>

$$
f_{\text{policy}} = \frac{120\ \text{Hz}}{4} = 30\ \text{Hz}, \qquad
N_{\text{steps}} = 20\ \text{s} \times 30\ \text{Hz} = 600
$$

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/006-tutorial-3-understand-the-task-scene-and-control/fig1.svg' | relative_url }}" alt="Policy at 30 Hz outputs a 6-D action; joint target equals measured position plus scaled action; physics steps four times at 120 Hz; observations go back to the policy"></div>
  <figcaption><strong>Figure 1.</strong> One policy step. The action is added to the <em>measured</em> joint position and held for four 120 Hz physics steps.</figcaption>
</figure>

## Code & config

| Item | Input | Output / meaning | Example |
| :--- | :--- | :--- | :--- |
| `SO101SceneCfg(num_envs=4096, env_spacing=0.9)` | number of envs, spacing | 4096 scenes laid out on a grid | origin of env *i*: `env_origins[i]` [frame_id=world → child=env_origin_i] = (0.9·col, 0.9·row, 0) m (grid layout inferred) |
| `sim.dt = 1/120` | time step [s] | one physics step = 8.33 ms | — |
| `decimation = 4` | integer | policy at 30 Hz | — |
| action (relative joint pos) | `(4096, 6)` | joint target = measured position + scale · action | see below |
| contact sensor | jaw / vial contact | contact force or flag | `jaw_contact: (4096, 2)` bool (shape is a generic example) |

One environment's action, in joint space, relative to the measured joint positions:

```text
action = [0.010, -0.020, 0.000, 0.033, -0.005, 0.020]
```

Joint 1 aims +0.010 rad from where it is now, joint 2 −0.020 rad, …, and the gripper jaw +0.020 rad. The limits come in the next section (MDP): at most 0.033 rad for the five arm joints and 0.02 rad for the jaw.

<aside class="sn-note" markdown="1">
**Frames.** The action is a joint-space quantity, so it has no frame. The documentation does not state the reference frame for the scene layout (desk and rack positions); check `pos=` and `env_origins` in the code with `grep`.
</aside>

## Connection to locomotion

### Robust quadruped locomotion
Isaac Lab's locomotion examples have the same structure: physics `dt` and decimation determine the policy rate. Matching the policy rate to the real Vision60 control loop is the first step of sim-to-real. Here it is 120/4 = 30 Hz; locomotion usually runs faster (outside the scope of this page).

A **relative joint-position action** ("current angle + a small delta") cannot jump far in one step. Keep in mind how it differs from the "default pose + offset" action common in locomotion: is the reference the **measured position** or the **default pose**?

`SO101_CFG` carries **identified actuator dynamics**. As with the actuator network in Hwangbo 2019, the real motor behaviour has to be in simulation for the policy to produce the same forces on hardware.

### Sim-to-real honesty
"No scripted grasp" is a sim-to-real honesty rule. In locomotion the equivalents are "don't hide falls with resets" and "don't force foot contact in code".

## Try it

Find the timing settings:

```bash
grep -rn -E "decimation|dt *=|episode_length_s" src/isaaclab_tutorial/tasks/place_vial/config/so101/env_cfg.py
```

<p class="sn-opt"><code>-E</code> use extended regular expressions · <code>|</code> inside the pattern means "or". Expected (line numbers and format are illustrative): <code>…env_cfg.py:150: self.decimation = 4</code> / <code>…:151: self.sim.dt = 1 / 120</code> / <code>…:152: self.episode_length_s = 20.0</code></p>

Launch with a handful of environments instead of 4096:

```bash
uv run isaaclab zero_agent --task IsaacTutorial-Place-Vial-SO101 --num_envs 4 --viz newton_gl
```

<p class="sn-opt"><code>zero_agent</code> always sends action 0 · <code>--num_envs 4</code> four copies of the scene · <code>--viz newton_gl</code> open the Newton viewer. With action 0 the joint target equals the measured position, so the arm should stay almost still (inferred).</p>

## Basics

<div class="sn-callout basics" markdown="1">
**num_envs and GPU memory**

**What:** a classroom where 4096 students solve the same exercise at once. The bigger the classroom (GPU), the more practice happens per second.

**Why it matters:** reinforcement learning needs a lot of experience. More environments mean more experience per second, but every state and observation tensor has shape `(num_envs, …)`, so VRAM (GPU memory) use grows in proportion.

**Here:** the default is 4096. Watch "GPU-Util" (how busy the GPU is) and "Memory-Usage" (VRAM) in `nvidia-smi` and adjust. For debugging, go small, e.g. `--num_envs 4`.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. What are the physics rate, the decimation and the policy rate?</summary>

120 Hz, 4, 30 Hz.

</details>

<details class="study-answer" markdown="1">
<summary>2. How many policy steps are in a 20 s episode?</summary>

20 × 30 = 600.

</details>

<details class="study-answer" markdown="1">
<summary>3. What is the action added to when forming the joint target?</summary>

The measured current joint position.

</details>

<details class="study-answer" markdown="1">
<summary>4. Is there code that attaches the vial to the gripper?</summary>

No. The grasp happens through contact physics only.

</details>

<details class="study-answer" markdown="1">
<summary>5. How should <code>is_finite_horizon=False</code> be read?</summary>

Running out of time is treated as a truncation, not as a failure (partly inferred).

</details>

<details class="study-answer" markdown="1">
<summary>6. (Basics) If num_envs doubles, what happens to VRAM use?</summary>

The per-environment tensors roughly double; the fixed part stays the same.

</details>

## References

- [Isaac Lab tutorial — Scene and control](https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#scene-and-control)
