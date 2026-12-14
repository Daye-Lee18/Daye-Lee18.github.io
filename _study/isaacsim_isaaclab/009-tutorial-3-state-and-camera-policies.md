---
layout: study-note
kind: doc
title: "Tutorial 3. State and camera policies"
description: "The camera config inherits the state config, adds a wrist camera and exports the state observations as a teacher_state group, so a state teacher can be distilled into a camera student."
category: IsaacSim
section: Tutorial
page_no: 9
importance: 9
date: 2026-12-13
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#state-and-camera-policies
related: [Locomotion, SLAM, Digital Twin]
thumbnail: assets/img/study/isaaclab/thumbs/009-tutorial-3-state-and-camera-policies.svg
permalink: /study/isaacsim_isaaclab/009-tutorial-3-state-and-camera-policies/
---

## Key ideas

- **State policy:** `SO101VialEnvCfg`, the fully observed baseline.
- **Camera policy:** `SO101VialCameraEnvCfg` in `camera_env_cfg.py` inherits the state config, adds a wrist camera, and replaces the actor observations with **image + proprioception**.
- The camera config also exports the state actor's observations as a **separate observation group** called `teacher_state`. The state teacher reads this group during distillation.
- The deployed student uses **only** wrist RGB and proprioception.
- So one environment produces two kinds of observation at once: one for the student (camera) and one for the teacher (ground-truth state).

<aside class="sn-note" markdown="1">
**Distillation (teacher → student)** — the teacher is a policy already trained well with RL on ground-truth state. The student sees only inputs available on the real robot (camera, joints). At each moment the teacher's action is used as the label and the student learns to copy it by **supervised learning** (learning with correct answers). The signal is much denser than in RL, so the student learns fast.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/009-tutorial-3-state-and-camera-policies/fig1.svg' | relative_url }}" alt="teacher_state group feeds the PPO-trained state teacher; policy group with wrist RGB feeds the camera student; the loss compares the two actions and updates the student only"></div>
  <figcaption><strong>Figure 1.</strong> One environment, two observation groups. Only the student is updated and deployed.</figcaption>
</figure>

## Observation groups

The page gives only the image size, so the shapes below are generic examples.

| Group | Read by | Contents | Shape (example) | Available on hardware? |
| :--- | :--- | :--- | :--- | :--- |
| `policy` (camera actor) | student | 2 wrist RGB frames + noisy joint positions and targets + previous action | image `(N, 2, 48, 64, 3)` uint8, proprio `(N, 18)` | yes: wrist camera, encoders |
| `teacher_state` | teacher | same as the state actor (vial position [frame_id=rack → child=vial], …) | `(N, d_state)`, e.g. `(N, 57)` | no (ground-truth object state) |
| `critic` | critic during training | privileged state + jaw contact | `(N, d_c)` | no |

One distillation step for a single environment:

```text
teacher: teacher_state         -> a_T = [0.012, -0.018, 0.000, 0.030, -0.004, 0.018] rad
student: 2 images + proprio    -> a_S = [0.008, -0.010, 0.002, 0.020, -0.001, 0.015] rad
loss   : mean((a_T - a_S)^2)   ≈ 4.6e-5 rad²   (only the student is updated)
```

$$
\mathcal{L} = \frac{1}{6}\sum_{j=1}^{6} \left(a^{T}_j - a^{S}_j\right)^2
$$

<aside class="sn-note" markdown="1">
**Camera frame** — camera_optical_frame (z forward, x right, y down). The camera is mounted on the wrist, so [frame_id=gripper → child=camera_optical_frame] is fixed. The page does not give the mounting pose; check `offset` in `camera_env_cfg.py`.
</aside>

## Connection to locomotion

### Robust quadruped locomotion
This is **the same structure** as this weekend's paper, Lee 2020. Lee 2020: teacher = terrain heights around the feet, contacts and friction (privileged); student = joint and IMU history (TCN). This tutorial: teacher = ground-truth object state; student = wrist camera. Miki 2022 and Extreme Parkour are the versions where the student input is a height map or a depth camera.

The implementation pattern carries over directly: create a `perceptive_env_cfg.py` that inherits the locomotion state config, put the exact height scan in the `teacher_state` group and a noisy height scan (or depth image) in the `policy` group.

### SLAM and Digital Twin
The student has to cope with the real sensor quality (noise, latency, resolution), so matching the simulated sensor-noise model to real LiDAR and camera logs largely decides performance (inferred).

## Try it

Check the observation group names:

```bash
grep -n -E "teacher_state|class .*ObsGroup|Camera" src/isaaclab_tutorial/tasks/place_vial/config/so101/camera_env_cfg.py
```

<p class="sn-opt">Expected (format is illustrative): <code>…:40: teacher_state: …</code> / <code>…:25: wrist_camera = …Camera…Cfg(</code></p>

Look at the distillation settings:

```bash
ls src/isaaclab_tutorial/tasks/place_vial/config/so101/agents/
```

<p class="sn-opt">Expect separate files for the PPO settings and the distillation settings (check the actual names in the output).</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Supervised learning vs. reinforcement learning**

**What:** supervised learning is "copying from the answer sheet"; reinforcement learning is "finding the answer yourself, hearing only the score".

**Why it matters:** camera input is high-dimensional, so learning it with RL from scratch is very slow. Copying a teacher that already performs well is much faster.

**Here:** the teacher is trained with RL (PPO); the student is trained by supervised learning (distillation) with the teacher's actions as labels. The loss (how wrong the student is) is the difference between the two actions.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. How is the camera config related to the state config?</summary>

It inherits the state config, adds a camera and replaces the actor observations.

</details>

<details class="study-answer" markdown="1">
<summary>2. Who reads the <code>teacher_state</code> group, and when?</summary>

The state teacher, during distillation.

</details>

<details class="study-answer" markdown="1">
<summary>3. What are the inputs of the deployed student?</summary>

Wrist RGB and proprioception.

</details>

<details class="study-answer" markdown="1">
<summary>4. Why must the teacher be trained first?</summary>

The teacher produces the target actions that the student copies.

</details>

<details class="study-answer" markdown="1">
<summary>5. Compare the teacher and student inputs of Lee 2020 with this tutorial.</summary>

Lee: teacher = terrain, contact, friction; student = joint and IMU history. Tutorial: teacher = object state; student = wrist camera + joints.

</details>

<details class="study-answer" markdown="1">
<summary>6. (Basics) Why is distillation supervised learning?</summary>

It has a label, the teacher's action, and learns to reduce the difference from it.

</details>

## Related

- [Paper review: Lee et al. 2020]({{ '/study/isaacsim_isaaclab/papers/lee-2020-learning-quadrupedal-locomotion-over-challenging-terrain/' | relative_url }}) — the same teacher–student pattern for blind locomotion

## References

- [Isaac Lab tutorial — State and camera policies](https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#state-and-camera-policies)
