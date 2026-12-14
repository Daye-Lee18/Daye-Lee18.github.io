---
layout: blog-note
kind: paper
title: "Learning agile and dynamic motor skills for legged robots"
description: "Closing the sim-to-real gap on ANYmal with an actuator network learned from real hardware data, then training command-following, high-speed and fall-recovery policies purely in simulation."
categories: [Paper Review]
tags: [legged-locomotion, sim-to-real, actuator-network, ANYmal]
date: 2026-12-06
authors: "J. Hwangbo, J. Lee, A. Dosovitskiy, D. Bellicoso, V. Tsounis, V. Koltun, M. Hutter"
authors_short: "Hwangbo et al."
year: 2019
venue: "Science Robotics"
source_url: https://arxiv.org/abs/1901.08652
source_label: "arXiv:1901.08652"
thumbnail: assets/img/blog/papers/thumbs/hwangbo-2019-agile-dynamic-motor-skills.svg
permalink: /blog/papers/hwangbo-2019-agile-dynamic-motor-skills/
redirect_from:
  - /study/isaacsim_isaaclab/papers/hwangbo-2019-agile-dynamic-motor-skills/
---

## Problem

ANYmal is a 32 kg quadruped with 12 series elastic actuators (SEA, actuators that pass torque through a spring). Its rigid-body dynamics are well understood, but the path from a commanded joint position to the torque that actually appears at the joint is not: motor control loops, communication delays and the spring all sit in between. Analytical actuator models of this chain have around a hundred parameters and were not accurate enough to train a controller that transfers.

<aside class="sn-note" markdown="1">
**Reality gap** — the difference between how the simulator and the real robot respond to the same command. A policy trained in simulation fails on hardware when this gap is large.
</aside>

## Key idea

Keep the parts that are easy to model analytically (the rigid-body system and contacts) and **learn** the part that is not (the actuator). The resulting hybrid simulator is fast enough for reinforcement learning and close enough to reality that policies transfer without any tuning on the robot.

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/blog/papers/hwangbo-2019-agile-dynamic-motor-skills/fig1.svg' | relative_url }}" alt="Training loop: policy outputs joint targets, actuator net converts to torque, rigid-body simulator steps, state history feeds back"></div>
  <figcaption><strong>Figure 1.</strong> The training loop. The policy outputs joint-position targets; the actuator network turns them into torques; the rigid-body simulator advances the state.</figcaption>
</figure>

## Method

### Actuator network
An MLP with three hidden layers of 32 units (softsign activation) maps a short history of joint-position errors and joint velocities (at t, t − 0.01 s and t − 0.02 s) to joint torque. It was trained on less than four minutes of data collected at 400 Hz from all 12 joints while the robot tracked sine-wave foot trajectories and was pushed by hand. Validation error was 0.74 Nm, against 3.55 Nm for an ideal actuator model.

### Policy
- **Network:** MLP with hidden layers of 256 and 128 units, `tanh` activation.
- **Observation:** gravity direction in the body frame, base height, base linear and angular velocity, joint positions and velocities, a sparse joint-state history, the previous action, and the velocity command.
- **Action:** joint-position targets, converted to torque by a low-gain PD controller ($k_p = 50$ Nm/rad, $k_d = 0.1$ Nm·s/rad).

$$
\tau = k_p\,(q^{*} - q) - k_d\,\dot q
$$

- **Algorithm:** TRPO, with γ = 0.9988 for locomotion and 0.993 for recovery.

### Robustness
- 30 robot models with randomized link masses (±15%), centre-of-mass positions and joint positions (±2 cm).
- Strong noise on observed joint velocity (±0.5 rad/s), base linear velocity (±0.08 m/s) and angular velocity (±0.16 rad/s).
- Initial states are sampled half from previous trajectories and half from a random distribution.

### Curriculum on the cost
All cost terms except the objective are multiplied by a factor $k_c$ that starts at 0.3 and grows towards 1:

$$
k_{c,\,j+1} = \left(k_{c,\,j}\right)^{k_d}, \qquad k_{c,0} = 0.3,\; k_d = 0.997
$$

The robot first learns *to move*, then learns to move *nicely*. Without it, heavy torque and velocity penalties make standing still the easiest solution.

<aside class="sn-note" markdown="1">
Each training run used one desktop (one CPU, one GPU): about 4 hours for locomotion, 11 hours for fall recovery.
</aside>

## Results

| Metric | Learned policy | Model-based controller |
| :--- | :--- | :--- |
| Mean linear-velocity error | 0.143 m/s | 0.231 m/s |
| Mean yaw-rate error | 0.174 rad/s | 0.278 rad/s |
| Mean torque | 8.23 Nm | 11.7 Nm |
| Mean mechanical power | 78.1 W | 97.3 W |

- **High speed:** 1.5 m/s on hardware (1.58 m/s in simulation), 25% above the previous ANYmal record of 1.2 m/s, using the full 40 Nm torque and 12 rad/s joint speed.
- **Fall recovery:** stood up from nine random poses, including nearly upside down, each in under 3 seconds.
- **Ablation:** policies trained with an ideal or an analytical actuator model could not take a single step on the real robot.
- **Durability:** the same policies kept working for three months through hardware changes (about 2 kg of extra mass, a drive with a 3× stiffer spring).

## Limitations

- Reward and initial-state design still needed expert tuning: about two days for locomotion and a week for recovery.
- Each new robot needs its own rigid-body model and actuator data. Actuators are assumed independent, which may not hold for coupled hydraulics.
- One network learns one skill; generalizing across skills is left to future work.
- Flat ground and proprioception only. Rough terrain and perception come in later work (Lee et al. 2020, Miki et al. 2022).

## Reproducing in Isaac Lab

- **Actuator network:** use `ActuatorNetMLPCfg` (or `ActuatorNetLSTMCfg`) in the robot's `ArticulationCfg.actuators`. `input_idx` selects the history steps; `network_file` points to the trained TorchScript model. The ANYmal-C asset config already uses an LSTM actuator network.
- **Action:** `JointPositionActionCfg` with `use_default_offset=True`. The paper's $k_p$/$k_d$ correspond to the actuator config's `stiffness` and `damping`.
- **Observation noise:** `noise=Unoise(n_min, n_max)` on each `ObservationTermCfg`; history via `history_length`. Terms: `projected_gravity`, `base_lin_vel`, `base_ang_vel`, `joint_pos_rel`, `joint_vel_rel`, `last_action`, `generated_commands`.
- **Randomization:** EventTerms such as `randomize_rigid_body_mass` and `push_robot`. (The exact name of the centre-of-mass randomization event in 3.0 still needs checking.)
- **Cost curriculum:** `CurriculumTermCfg` with `mdp.modify_reward_weight` to ramp penalties like `action_rate_l2` and `dof_torques_l2`.
- **Network:** in the `rsl_rl` runner config, `actor_hidden_dims=[256, 128]` and `activation="tanh"` (the default is usually ELU).

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Why did policies trained with the analytical actuator model fail on hardware?</summary>

The SEA's amplitude-dependent response time and many delay sources could not be modelled or hand-tuned accurately, so the delays were wrong.

</details>

<details class="study-answer" markdown="1">
<summary>2. Which cost terms were <em>not</em> scaled by the curriculum factor?</summary>

The objective terms: base-velocity error for locomotion, base-orientation cost for recovery.

</details>

<details class="study-answer" markdown="1">
<summary>3. Why <code>tanh</code> instead of ReLU in the policy?</summary>

Bounded activations keep actions from blowing up in states never seen in training, which made behaviour on hardware less aggressive.

</details>

<details class="study-answer" markdown="1">
<summary>4. What posture let the learned controller use 23–36% less torque?</summary>

A nominal knee posture 10–15° straighter than the model-based controller.

</details>

<details class="study-answer" markdown="1">
<summary>5. Why include joint-state history in the observation?</summary>

The authors' hypothesis: it lets the policy infer foot contact without force sensors.

</details>

<details class="study-answer" markdown="1">
<summary>6. How was the actuator-network data collected?</summary>

Sine-wave foot trajectories (5–10 cm, 1–25 Hz) plus manual pushes, logged at 400 Hz from all 12 joints in under four minutes; over a million samples.

</details>
