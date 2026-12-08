---
layout: study-note
kind: doc
title: "Ecosystem"
description: "What Isaac Lab is (and is not), which physics backends and renderers it can sit on, and the two ways to write an environment."
category: IsaacSim
section: Getting Started
page_no: 1
importance: 1
date: 2026-12-03
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/ecosystem
related: [Locomotion, Digital Twin]
thumbnail: assets/img/study/isaaclab/thumbs/001-ecosystem.svg
permalink: /study/isaacsim_isaaclab/001-ecosystem/
---

## Key ideas

- Isaac Lab is **not a simulator**. It is a framework for building robot-learning applications *on top of* a simulator, in the same way RoboSuite sits on MuJoCo or Isaac Gym sat on PhysX.
- It covers reinforcement learning, imitation learning, teleoperation and policy post-training, all running as many parallel copies of an environment on the GPU.
- The same scene, asset, sensor and task APIs work across several **physics backends**: Newton, Isaac Sim PhysX, and the standalone OvPhysX. Environment code does not import backend-specific modules.
- Physics, camera rendering and the interactive viewer are chosen **independently**. Newton can run with the Newton tiled camera or with OvRTX, without Isaac Sim installed at all.
- Newton is part of the default install. Isaac Sim is now an optional extra rather than a requirement.

<aside class="sn-note" markdown="1">
**Backend** — the engine that actually computes the physics (or the images). Isaac Lab talks to it through one shared interface.
</aside>

- There are two ways to write an environment. **Manager-based**: behaviour is split into managers (observation, reward, termination, event, curriculum, command, action) built from reusable term functions. **Direct**: one class implements observations, rewards, dones and resets itself, Isaac Gym style.
- Both styles expose the standard Gymnasium vectorized `Env` interface, so the same task works with RSL-RL, skrl, Stable Baselines 3 or RL Games.

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/001-ecosystem/fig1.svg' | relative_url }}" alt="Isaac Lab stack: tasks on top, shared APIs, then physics backends and renderers"></div>
  <figcaption><strong>Figure 1.</strong> Where Isaac Lab sits. Tasks and learning libraries talk to one set of APIs; the physics backend and renderer underneath can be swapped from the command line.</figcaption>
</figure>

## Code & config

| Name | Role |
| :--- | :--- |
| Newton | Warp-based GPU physics; offers MJWarp, VBD and MPM solver paths; runs without Isaac Sim |
| Isaac Sim PhysX | PhysX through the full Isaac Sim / Kit runtime |
| OvPhysX | PhysX as a standalone runtime, paired with kit-less OvRTX rendering |
| Newton Tiled Camera / OvRTX / Isaac RTX | The three renderer options, from fastest to most photo-real |
| `isaaclab.envs.mdp` | Library of reusable MDP terms used by manager-based tasks |
| `isaaclab_rl` | Wrappers for RSL-RL, skrl, SB3, RL Games |
| Hydra presets | Pick backend and hyperparameters from the command line |

## Connection to locomotion

### Robust quadruped locomotion
The velocity-tracking locomotion tasks are manager-based. Reward terms, terrain curriculum, observation noise and domain randomization are each separate terms, which is exactly what makes it easy to add a new robustness term (for example a foot-impact penalty) without touching the rest.

Because the backend is swappable, a policy trained on one physics engine can be checked on another before going to hardware. That is a cheap sim-to-sim robustness test.

### Digital Twin
Real-to-sim reconstruction (NuRec) turns real captures into simulation-ready scenes. That is the same direction as turning raw PCD scans into terrain assets.

## Try it

```bash
uv run isaaclab list_envs --show_presets
```

<p class="sn-opt"><code>uv run</code> run inside the project's environment · <code>list_envs</code> list every registered task · <code>--show_presets</code> also show which backends each task supports</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Simulator vs. framework**

**What:** a simulator computes physics, like a game engine. A framework is the code that organizes *what to simulate and how to learn from it*: tasks, rewards, resets, logging.

**Why it matters:** when something breaks, it tells you where to look. Robots flying apart is a simulator/solver issue; a reward that never increases is a framework/task issue.

**Here:** Isaac Lab is the framework; Newton, PhysX and OvPhysX are the simulators underneath it.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Is Isaac Lab a simulator?</summary>

No. It is a robot-learning framework that runs on top of a simulator backend.

</details>

<details class="study-answer" markdown="1">
<summary>2. Which physics backend works without Isaac Sim installed?</summary>

Newton (and also the standalone OvPhysX).

</details>

<details class="study-answer" markdown="1">
<summary>3. What is the difference between manager-based and direct environments?</summary>

Manager-based tasks are assembled from reusable terms grouped into managers; direct tasks implement everything inside one class.

</details>

<details class="study-answer" markdown="1">
<summary>4. Why can the same task be trained with RSL-RL or skrl?</summary>

Both environment styles expose the standard Gymnasium vectorized interface, and `isaaclab_rl` wraps each library to that interface.

</details>

<details class="study-answer" markdown="1">
<summary>5. (Basics) A policy's reward never rises. Simulator problem or framework problem first?</summary>

Framework/task first: reward terms, observations, resets. Simulator problems usually show up as unstable or exploding physics.

</details>
