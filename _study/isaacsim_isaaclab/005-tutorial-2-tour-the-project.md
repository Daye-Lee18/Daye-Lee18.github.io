---
layout: study-note
kind: doc
title: "Tutorial 2. Tour the project"
description: "How the tutorial repo separates reusable task logic from robot-specific config, and why isaaclab train works without a launcher script."
category: IsaacSim
section: Tutorial
page_no: 5
importance: 5
date: 2026-12-07
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#2-tour-the-project
related: [Locomotion, Digital Twin]
thumbnail: assets/img/study/isaaclab/thumbs/005-tutorial-2-tour-the-project.svg
permalink: /study/isaacsim_isaaclab/005-tutorial-2-tour-the-project/
---

## Key ideas

- The repo keeps **task logic shared across robots** apart from **SO-101-specific configuration**.
- Task logic lives in `tasks/place_vial/mdp/`: observations, rewards, terminations, events (things randomized on reset) and task geometry.
- Robot-specific settings live in `tasks/place_vial/config/so101/`. To add a robot, create a sibling folder next to `so101` and reuse `mdp/` as is.
- A different problem altogether (say, opening a door instead of placing a vial) gets a sibling of `place_vial` with its own MDP terms.
- The `isaaclab.tasks` entry point in `pyproject.toml` lets Isaac Lab find and import the package on its own.
- On import, `gym.register` runs and creates two task IDs. That is why `isaaclab train`, `play` and `benchmark` work without any launcher script inside the project.

<aside class="sn-note" markdown="1">
**Registering a task** — like writing a name and number into a phone book. `--task <ID>` only works if that ID was written in first; otherwise you get a "not found" error.
</aside>

```text
IsaacLabTutorial/
├── pyproject.toml              package info + entry point for task discovery
├── docs/SIM2REAL.md            training for and deploying to the real robot
├── src/isaaclab_tutorial/
│   ├── assets/                 workcell assets, reset-pose dataset
│   ├── tasks/place_vial/
│   │   ├── mdp/                observations, rewards, terminations, events, geometry
│   │   ├── reset/              reset dataset format, curriculum, generator
│   │   └── config/so101/       registration, state/camera configs, agents/
│   └── utils/                  evaluation, policy export, real-robot scripts
└── tests/                      behaviour and config tests
```

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/005-tutorial-2-tour-the-project/fig1.svg' | relative_url }}" alt="Shared mdp folder used by several robot config folders"></div>
  <figcaption><strong>Figure 1.</strong> One shared MDP, many robot configs. Adding a robot means adding a config folder, not rewriting the task.</figcaption>
</figure>

## Code & config

| Name | Role |
| :--- | :--- |
| `config/so101/__init__.py` | Calls `gym.register` for both task IDs |
| `isaaclab.envs:ManagerBasedRLEnv` | Generic manager-based environment class the state task is attached to |
| `SO101VialEnvCfg` | Full config of the state task (`env_cfg_entry_point`) |
| `SO101VialCameraEnvCfg` | Inherits the state config and adds the wrist camera |
| `SO101SceneCfg` | Scene: robot, desk, vial, rack, contact sensors, lights |
| `SO101StatePPORunnerCfg` | Default RSL-RL PPO settings (`rsl_rl_cfg_entry_point`) |

## Connection to locomotion

### Robust quadruped locomotion
A locomotion project can use the same shape: velocity-tracking rewards, terrain curriculum and observation noise in `tasks/locomotion/mdp/`, with `config/vision60/` and `config/anymal_c/` as siblings. Then the same MDP can be compared across robots by changing only the config.

The state task → camera task distillation here has the same structure as training a teacher on exact height maps and a student on noisy height maps.

### Digital Twin
Terrain assets built from real PCD scans would go in `assets/` and be loaded from the scene config. Keeping asset paths out of the MDP code means swapping terrain never touches task logic.

## Try it

```bash
grep -n -A3 "entry-points" pyproject.toml
```

<p class="sn-opt"><code>-n</code> show line numbers · <code>-A3</code> also print the 3 lines after each match</p>

```bash
grep -rn "gym.register" src/
```

<p class="sn-opt"><code>-r</code> search every subfolder. In the result, look for <code>entry_point</code>, <code>env_cfg_entry_point</code> and <code>rsl_rl_cfg_entry_point</code>.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Python packages and entry points**

**What:** a package is a labelled box of code. `pyproject.toml` is its shipping label: name, version, dependencies, and a list of things others may take out of the box (entry points).

**Why it matters:** Isaac Lab has no idea where your project lives. Installing the project (here with `uv sync`) records that label in the Python environment, and Isaac Lab scans every entry point in the `isaaclab.tasks` group to find your package.

**Here:** thanks to this, there is no copied `train.py` in the project; `isaaclab train --task ...` is enough.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. To use the same vial task with a new robot (e.g. Vision60), what do you add and where?</summary>

A `config/vision60/` folder next to `tasks/place_vial/config/so101/`. The `mdp/` folder is shared unchanged.

</details>

<details class="study-answer" markdown="1">
<summary>2. Why does <code>isaaclab train</code> work without a launcher script in the project?</summary>

The entry point makes Isaac Lab import the package, and the import runs `gym.register`, which ties each task ID to its environment, config and agent config.

</details>

<details class="study-answer" markdown="1">
<summary>3. What does each task ID observe?</summary>

`...-SO101`: full state, trained with PPO. `...-SO101-Camera`: 64×48 wrist RGB plus proprioception, distilled from the state policy.

</details>

<details class="study-answer" markdown="1">
<summary>4. Is <code>SO101VialCameraEnvCfg</code> written from scratch?</summary>

No. It inherits `SO101VialEnvCfg` and adds the wrist camera, so rewards and reset rules stay identical.

</details>

<details class="study-answer" markdown="1">
<summary>5. (Basics) What happens if you run the task before installing the project?</summary>

The entry point is not registered, the package is never imported, and the task ID does not exist, so you get a "no such environment" error.

</details>
