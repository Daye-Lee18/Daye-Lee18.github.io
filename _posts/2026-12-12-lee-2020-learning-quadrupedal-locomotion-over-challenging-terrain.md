---
layout: blog-note
kind: paper
title: "Learning quadrupedal locomotion over challenging terrain"
description: "A blind ANYmal controller that walks over mud, snow, rubble and streams: a privileged teacher trained with RL is distilled into a proprioceptive TCN student, with an adaptive terrain curriculum and a foot-trajectory prior."
categories: [Paper Review]
tags: [legged-locomotion, sim-to-real, teacher-student, ANYmal]
date: 2026-12-12
authors: "J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter"
authors_short: "Lee et al."
year: 2020
venue: "Science Robotics"
source_url: https://arxiv.org/abs/2010.11251
source_label: "arXiv:2010.11251"
thumbnail: assets/img/blog/papers/thumbs/lee-2020-learning-quadrupedal-locomotion-over-challenging-terrain.svg
permalink: /blog/papers/lee-2020-learning-quadrupedal-locomotion-over-challenging-terrain/
redirect_from:
  - /study/isaacsim_isaaclab/papers/lee-2020-learning-quadrupedal-locomotion-over-challenging-terrain/
---

Science Robotics 5(47), 2020. Robots: ANYmal-B and ANYmal-C. Notes written over two sessions (method on Dec 12, experiments and reproduction on Dec 13).

## Problem

On rough natural terrain (mud, snow, dense vegetation, rubble, running water) hand-designed state machines, reflexes and contact estimators break easily, and cameras and LiDAR are unreliable too. The goal is a **blind** controller (no exteroceptive sensors) that walks over such terrain using only joint encoders and an IMU.

## Key idea

- **Privileged learning (teacher–student).** A teacher that sees ground truth available only in simulation (terrain, contacts, friction) is trained with RL. A student that sees only a history of body sensing then learns to imitate the teacher's action and latent (compressed internal representation) with DAgger (imitation learning where the student drives and the teacher labels the states it visits).
- **TCN student.** A temporal convolutional network (1-D convolutions stacked along time) infers contact and slip **implicitly** from the last 2 s of history.
- **Adaptive terrain curriculum.** A particle filter (many candidates, resampled by score) keeps the terrain-parameter distribution at a **medium** traversability: neither too easy nor too hard.
- **Motion prior.** The policy does not output joints directly; it modulates a foot-trajectory generator (PMTG style).
- A **foot-trapping reflex** (lifting the foot higher when it gets caught) emerged without being programmed.

<aside class="sn-note" markdown="1">
**Privileged information** — quantities the simulator knows exactly but the real robot cannot measure (terrain shape around each foot, contact forces, friction). A policy may use them during training as long as the deployed policy does not depend on them.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/blog/papers/lee-2020-learning-quadrupedal-locomotion-over-challenging-terrain/fig1.svg' | relative_url }}" alt="Privileged observation feeds the teacher, trained with TRPO; proprioceptive history feeds the TCN student, trained with DAgger to imitate action and latent; both output a 16-D action that drives a foot trajectory generator, IK and PD"></div>
  <figcaption><strong>Figure 1.</strong> Teacher–student training. Only the student, with its 2 s proprioceptive history, is deployed.</figcaption>
</figure>

## Method

### Teacher observation
The privileged input $x_t$ has 71 dimensions (Table S4):

| Term | Dim | Unit | Frame | Available on hardware? |
| :--- | :--- | :--- | :--- | :--- |
| terrain normal at each foot | 12 | unit vector | not stated in the paper summary | no |
| height scan around each foot (9 points on a 10 cm-radius circle) | 36 | m | not stated (probably height relative to the foot) | no (blind) |
| foot contact force | 4 | N | — | no |
| foot contact state | 4 | bool | — | no |
| thigh contact state | 4 | bool | — | no |
| shank contact state | 4 | bool | — | no |
| foot–ground friction coefficient | 4 | — | — | no |
| external force on the base | 3 | N | base (presumably) | no |

The teacher compresses $x_t$ into a latent $l_t$ with an MLP (tanh, 72 → 64), concatenates the proprioceptive observation $o_t$, and outputs the action through an MLP of 256-128-64.

### Student observation
The student input $H$ has 60 channels per time step × N = 100 steps (0.02 s apart, i.e. 2 s of history): `H: (100, 60)`.

- Proprioceptive terms in Table S4: command direction 2, turning command 1, gravity direction 3, base angular velocity 3, base linear velocity 3, joint positions and velocities 24, foot phase sin/cos 8, leg frequencies 4 = **48**. The table does not account for all 60 channels; the rest are presumably previous foot targets and similar (not named in the source).
- Linear and angular velocity frames are not stated; they are usually expressed in base_link axes (the twist of [frame_id=odom → child=base_link]).
- The student receives **no** terrain, contact or friction information.

### Action
- Action `(16,)` = 4 legs × (1 frequency + 3 foot-position residual).
- Foot target $r = F(\phi) + \Delta r$, where $F$ is a trajectory generator with base frequency $f_0 = 1.25$ Hz and swing height $h = 0.2$ m. Initial phases are random.
- Foot targets are expressed in the **horizontal hip frame** [frame_id=hip_horizontal_i → child=foot_i], converted to joint targets by analytic IK (inverse kinematics), then tracked by joint PD.
- Example for one leg (generic): `[Δf=0.10 Hz, Δx=0.02, Δy=-0.01, Δz=0.03 m]` → a slightly faster step, 2 cm further forward and 3 cm higher than the base trajectory.
- Policy at 50 Hz (0.02 s), PD at 400 Hz. Actuators use the learned actuator network from Hwangbo 2019.

### Teacher reward

$$
r = 0.05\,r_{lv} + 0.05\,r_{av} + 0.04\,r_{b} + 0.01\,r_{fc} + 0.02\,r_{bc} + 0.025\,r_{s} + 2\times10^{-5}\,r_{\tau}
$$

- $r_{lv}$: linear velocity along the command direction (saturates at 0.6 m/s); $r_{av}$: turning rate; $r_b$: base stability (penalizes vertical velocity and roll/pitch rate); $r_{fc}$: foot clearance during swing; $r_{bc}$: base collision; $r_s$: smoothness (second difference of the foot targets); $r_\tau$: torque.

### Terrain and curriculum
- Procedural terrains: hills (Perlin noise, roughness 0–0.05 m, amplitude 0.2–3.0 m, friction N(0.7, 0.2)), slippery hills (friction N(0.3, 0.1)), steps (width 0.1–0.5 m, height 0.05–0.3 m), stairs (height 0.02–0.2 m). Friction lower bound 0.1.
- A terrain counts as traversed when forward speed > 0.2 m/s. Target traversability is [0.5, 0.9]. Ten particles per terrain type, six trajectories per particle, updated every ten iterations.

### Training
- **Teacher:** TRPO, γ = 0.995, batch 80,000, 10,000 iterations, episodes of at most 400 steps. About 12 hours.
- **Student:** DAgger with loss = squared action error + squared latent error. Adam, lr 5e-4, batch 20,000, 4,000 iterations. About 4 hours for TCN-100.

$$
\mathcal{L} = \lVert a^{T}_t - a^{S}_t \rVert^2 + \lVert l^{T}_t - l^{S}_t \rVert^2
$$

<aside class="sn-note" markdown="1">
Simulator: RaiSim, on a desktop with an i7-8700K and an RTX 2080.
</aside>

## Experiments

- **Robots:** ANYmal-B and ANYmal-C, which differ in kinematics, inertia and actuators. The **same controller was used on both generations without tuning**.
- **Outdoors:** mud, moss, sand, snow-covered slopes, rubble, dense vegetation, running water (a stream), wet forest, steep mountain trails. **Indoors:** wobbling boards and rubble.
- **DARPA SubT Urban Circuit:** two ANYmal-B robots on four 60-minute missions.
- **Baseline:** the existing model-based controller.

## Results

| Terrain | Mean speed (learned) | Mean speed (baseline) | Mechanical COT (learned) | COT (baseline) |
| :--- | :--- | :--- | :--- | :--- |
| Moss | 0.452 m/s | 0.199 m/s | 0.423 | 0.625 |
| Mud | 0.338 m/s | 0.197 m/s | 0.692 | 0.931 |
| Vegetation | 0.248 m/s | — (failed often) | 1.23 | — |

<aside class="sn-note" markdown="1">
**COT (cost of transport)** — energy used per distance travelled and per unit weight. Lower is more efficient.
</aside>

- Climbed a 16.8 cm step. With a 10 kg payload (22.7% of body weight, a **condition never seen in training**) it still climbed a 13.4 cm step; the baseline could not climb any step with the payload.
- Heading error stayed within about 10° with or without payload (the baseline drifted up to about 30°).
- **Foot-trapping reflex:** maximum front-foot height on flat ground was 12.9 / 13.6 cm; when a foot was trapped it rose to 22.5 / 18.5 cm.
- **SubT:** zero failures in four missions; to the authors' knowledge the first use of an RL locomotion controller in a competitive field deployment.

### Ablations
- **History length:** under a 50 N lateral push, TCN-100 was displaced 35.5% less than TCN-1. Steps need a long history.
- **No privileged learning:** training a TCN-20 directly with RL failed on slopes and steps.
- **No adaptive curriculum:** lower teacher reward and success rate.
- **GRU** (a recurrent network) performed between TCN-20 and TCN-100 and trained more slowly.

## Limitations

- Only a trot gait was shown.
- Being blind, the controller cannot avoid hazards it cannot feel (a cliff edge, for example), and its gait is conservative.
- Future work stated by the authors: combine proprioception with exteroception (cameras, LiDAR). That is Miki et al. 2022.

## Reproducing in Isaac Lab

- **Teacher–student structure:** the same pattern as Isaac Lab note 9 (State and camera policies).
  - Add a `teacher_state` observation group to the locomotion state config: `height_scan` (a RayCaster with a circular pattern around each foot, 9 points per foot), `contact_forces` (ContactSensor on feet, thighs and shanks), the friction coefficient (the value randomized by an event, exposed as an observation term) and the external force (the push-event value).
  - `policy` group: joint positions and velocities, IMU (gravity direction, angular velocity), command and previous action only.
  - Train the student with RSL-RL's distillation configuration (see the distillation cfg in the Isaac Lab tutorial's `agents/`).
- **History input (TCN):** stack 100 steps with the observation term's history setting (`history_length`; the name is from 2.x, check it in 3.0) or plug a TCN/GRU policy module into RSL-RL. 50 Hz × 100 = 2 s.
- **Curriculum:** Isaac Lab's default `terrain_levels` curriculum (Rudin 2021, which we already use) means "walk well, move up a level". Lee 2020's particle-filter version keeps traversability within 0.5–0.9 and is finer-grained. It can be implemented as a new term in the curriculum manager.
- **Action space:** Isaac Lab's default locomotion action is a joint-position offset. A foot-trajectory generator + IK as in Lee 2020 needs a new action term with phase state. Keeping joint offsets is also an option.
- **Vision60 hardware:** a blind policy can be deployed without LiDAR. With only encoders and an IMU, the hardware interface stays simple; base linear velocity, however, needs a state estimator (leg odometry).
- **SLAM:** the linear-velocity observation depends on state estimation (leg odometry + IMU). Replacing it with the velocity from SLAM's LIO (LiDAR-inertial odometry) could be more accurate, but its noise characteristics then have to be included in training (inferred).
- **Digital Twin:** converting the point cloud (PCD) of a real site into a terrain mesh and loading it as Isaac Lab terrain allows evaluation on the "real site" instead of procedural terrain. The height scan then comes from that mesh via RayCaster.

## Self-check

<details class="study-answer" markdown="1">
<summary>1. What is the total dimension of the teacher's privileged input, and its largest term?</summary>

71; the height scan around the feet (36).

</details>

<details class="study-answer" markdown="1">
<summary>2. What is the shape of the student input and how long is its history?</summary>

`(100, 60)`, 2 seconds.

</details>

<details class="study-answer" markdown="1">
<summary>3. How are the 16 action dimensions made up?</summary>

4 legs × (1 frequency + 3 foot-position residual).

</details>

<details class="study-answer" markdown="1">
<summary>4. The student loss is the difference between what and what?</summary>

The student's and teacher's actions, and their latent vectors.

</details>

<details class="study-answer" markdown="1">
<summary>5. What traversability range does the adaptive curriculum try to keep?</summary>

0.5 to 0.9.

</details>

<details class="study-answer" markdown="1">
<summary>6. In which frame are foot targets given, and how do they become joint targets?</summary>

The horizontal hip frame; analytic IK gives joint targets, which joint PD tracks.

</details>

<details class="study-answer" markdown="1">
<summary>7. What were the mean speeds of the learned and baseline controllers on moss?</summary>

0.452 m/s vs 0.199 m/s.

</details>

<details class="study-answer" markdown="1">
<summary>8. What step height was climbed with a 10 kg payload, and was a payload used in training?</summary>

13.4 cm. No payload was used in training.

</details>

<details class="study-answer" markdown="1">
<summary>9. Which experiment showed the difference between TCN-100 and TCN-1?</summary>

Under a 50 N lateral push, TCN-100 was displaced 35.5% less.

</details>

<details class="study-answer" markdown="1">
<summary>10. What happens if the student architecture is trained directly with RL, without privileged learning?</summary>

It fails on slopes and steps.

</details>

<details class="study-answer" markdown="1">
<summary>11. What is the paper's main limitation, and which paper follows it up?</summary>

Being blind, it cannot avoid hazards it cannot feel and its gait is conservative; Miki et al. 2022 adds exteroception.

</details>

<details class="study-answer" markdown="1">
<summary>12. Which two sensor configs would go into the teacher observation in Isaac Lab?</summary>

RayCaster (height scan) and ContactSensor (contact forces and states).

</details>
