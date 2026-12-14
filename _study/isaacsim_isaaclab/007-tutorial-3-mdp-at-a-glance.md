---
layout: study-note
kind: doc
title: "Tutorial 3. MDP at a glance"
description: "The vial task's MDP in six boxes: action, state and camera actor observations, critic observations, events, rewards and terminations."
category: IsaacSim
section: Tutorial
page_no: 7
importance: 7
date: 2026-12-09
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#mdp-at-a-glance
related: [Locomotion, SLAM]
thumbnail: assets/img/study/isaaclab/thumbs/007-tutorial-3-mdp-at-a-glance.svg
permalink: /study/isaacsim_isaaclab/007-tutorial-3-mdp-at-a-glance/
---

## Key ideas

- The MDP (Markov Decision Process: the observe → act → reward loop) is read as six boxes: action, actor observations (state and camera), critic observations, events, rewards and terminations.
- **Action:** offsets of at most 0.033 rad for the five arm joints and 0.02 rad for the single jaw joint, all relative to the measured position.
- **State actor observations:** joint positions, velocities and targets, the previous action, end-effector (fingertip) and vial state, the vial position **in the rack frame**, placement features, and latched progress flags (once on, they stay on).
- **Camera actor observations:** no object state. Two stacked 64×48 wrist RGB frames plus noisy joint readings, targets and previous action.
- **Critic observations:** privileged state (ground truth available only in training) plus jaw contact flags.
- **Events:** reset pose sampling and moderate randomization of vial mass and friction.
- **Rewards:** progress towards the cap, shaping that brings the grasped vial towards the nearest hole, one-time milestones for grasp, lift and insert, a success bonus, a penalty for dropping the vial, and small costs on action rate, joint velocity and joint limits.
- **Terminations:** successful placement, vial dropped or out of bounds, abnormal robot state, time-out.
- **Reused terms:** core Isaac Lab MDP terms and terms from the lift task (`body_state_b`, `out_of_bound`, `abnormal_robot_state`).
- Apart from the image size and the action limits, the page gives **no units or shapes for observations**.

<aside class="sn-note" markdown="1">
**Asymmetric actor-critic** — the actor (the network that picks actions) must see only what the real robot can measure, otherwise it cannot be deployed. The critic (the network that scores how good a state is) is used only in training and is never deployed, so it may see the answer. A more accurate critic makes actor learning more stable.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/007-tutorial-3-mdp-at-a-glance/fig1.svg' | relative_url }}" alt="State and camera actor observations feed the deployed actor; critic observations feed the training-only critic; action, events, rewards and terminations on the right"></div>
  <figcaption><strong>Figure 1.</strong> The six boxes of the vial MDP. Only the actor path is deployed.</figcaption>
</figure>

## Observations and actions

The shapes and values below are **generic examples**; the documentation does not give them.

| Group | Term | Shape (example) | Unit | Value (one env) | Frame | Available on hardware? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| action | 5 arm + 1 jaw offsets | `(N, 6)` | rad | `[0.010,-0.020,0.000,0.033,-0.005,0.020]` | joint space (relative to measured position) | — |
| state actor | joint_pos | `(N, 6)` | rad | `[0.12,-0.85,1.10,0.40,0.00,0.30]` | joint space (joint zero) | encoder |
| state actor | joint_vel | `(N, 6)` | rad/s | `[0.0,0.1,-0.2,0.0,0.0,0.0]` | joint space | differentiated encoder |
| state actor | vial position | `(N, 3)` | m | `(0.02,-0.01,0.05)` | [frame_id=rack → child=vial] | no (needs external tracking) |
| state actor | EE position | `(N, 3)` | m | `(0.18,0.00,0.12)` | not stated; the `_b` in `body_state_b` suggests [frame_id=base_link → child=ee] | encoder + forward kinematics |
| state actor | progress flags | `(N, k)` | bool | `[1,1,0,0]` (grasped, lifted) | — | computable (inferred) |
| camera actor | 2 wrist RGB frames | `(N, 2, 48, 64, 3)` or channel-stacked `(N, 48, 64, 6)` | uint8 [0, 255] | — | camera_optical_frame (z forward, x right, y down) | wrist camera |
| critic | privileged + jaw contact | `(N, d)` | mixed | jaw contact `[1,1]` | contact has no frame | no (simulation ground truth) |

- The page only says "privileged state observations"; it does not name the terms. Typical candidates: exact vial pose and velocity, the randomized mass and friction values, contact forces.
- Isaac Lab suffixes: `_w` = world, `_b` = base (a fixed base for this arm). `body_state_b` is a body state expressed in the base frame (inferred from the name).

<aside class="sn-note" markdown="1">
**Quaternion order** — Isaac Lab uses (w, x, y, z); ROS `geometry_msgs` uses (x, y, z, w).
</aside>

## Connection to locomotion

### Robust quadruped locomotion
A locomotion MDP fits the same six boxes. Actor = joints, IMU, velocity command and previous action (all measurable on the robot). Critic = friction, terrain heights, contact forces and external pushes (the same kind of privileged information as Lee 2020). Randomizing mass and friction in events is domain randomization.

The reward recipe (progress shaping + milestones + small regularization costs) carries over: velocity tracking (progress) + foot clearance and slip penalties + action-rate, joint-velocity and torque costs. The `abnormal_robot_state` termination corresponds to "base contact / flipped over" in locomotion.

### SLAM
Giving the vial position in the rack frame shows that observations expressed in a **frame that is meaningful for the task** are easier to learn from. It is the same idea as giving a height map in the base_link frame (rotated with yaw only) for locomotion (inferred).

## Try it

List the observation groups and terms:

```bash
grep -rn -E "class .*Cfg|ObsTerm|RewTerm|DoneTerm" src/isaaclab_tutorial/tasks/place_vial/config/so101/env_cfg.py | head -n 40
```

<p class="sn-opt"><code>-E</code> extended regex · <code>head -n 40</code> first 40 lines only. Expected (names are illustrative; check the real file): <code>…:60: class PolicyCfg(ObsGroup):</code> / <code>…:62: joint_pos = ObsTerm(func=mdp.joint_pos_rel)</code></p>

Print the real observation sizes (a generic example for when you build the env yourself instead of using Quickstart's `play`):

```python
# run with `uv run python`
print({k: v.shape for k, v in obs.items()})  # e.g. {'policy': torch.Size([4, 57]), 'critic': torch.Size([4, 80])}
```

## Basics

<div class="sn-callout basics" markdown="1">
**Reward shaping and milestones**

**What:** shaping is "a little praise the closer you get"; a milestone is "a certificate the first time you pass a stage".

**Why it matters:** with only "+1 on success", an early policy that has never succeeded gets no learning signal (the sparse-reward problem).

**Here:** cap-approach progress and hole-direction shaping give a steady signal, while the grasp, lift and insert milestones are paid **only once**, which stops the policy from farming points by repeating the same motion (inferred).
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. What are the maximum action magnitudes for the arm joints and the jaw?</summary>

Arm 0.033 rad, jaw 0.02 rad.

</details>

<details class="study-answer" markdown="1">
<summary>2. What does the camera actor not see?</summary>

Object state (vial and rack).

</details>

<details class="study-answer" markdown="1">
<summary>3. Which two things are added for the critic only?</summary>

Privileged state and the jaw contact flags.

</details>

<details class="study-answer" markdown="1">
<summary>4. Which two physical quantities do events randomize?</summary>

Vial mass and friction.

</details>

<details class="study-answer" markdown="1">
<summary>5. What are the four termination conditions?</summary>

Successful placement, vial dropped / out of bounds, abnormal robot state, time-out.

</details>

<details class="study-answer" markdown="1">
<summary>6. (Basics) What can go wrong if a milestone reward is paid every step?</summary>

The policy can learn to stay in that state and keep collecting the reward (inferred).

</details>

## References

- [Isaac Lab tutorial — MDP at a glance](https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#mdp-at-a-glance)
