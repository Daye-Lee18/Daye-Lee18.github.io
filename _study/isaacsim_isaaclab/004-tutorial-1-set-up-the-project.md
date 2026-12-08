---
layout: study-note
kind: doc
title: "Tutorial 1. Set up the project"
description: "Installing the tutorial project and seeing how tasks from an external package get registered with the isaaclab CLI."
category: IsaacSim
section: Tutorial
page_no: 4
importance: 4
date: 2026-12-06
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#1-set-up-the-project
related: [Locomotion, Digital Twin]
thumbnail: assets/img/study/isaaclab/thumbs/004-tutorial-1-set-up-the-project.svg
permalink: /study/isaacsim_isaaclab/004-tutorial-1-set-up-the-project/
---

## Key ideas

- The tutorial builds one task end to end: an **SO-101** arm (a small 6-DoF arm) picks up a vial and places it in a rack. It covers assets, a manager-based task, state and wrist-camera observations, RSL-RL training, policy distillation, tests and a sim-to-real preset.
- Requirements are Python 3.12, `uv`, Git with Git LFS, and an NVIDIA GPU. Physics runs on Newton with the MJWarp solver, so Isaac Sim is not needed.
- Setup is `git clone` followed by `uv sync`. The project's `pyproject.toml` pins Isaac Lab's `release/3.0.0` branch, so no separate Isaac Lab checkout is required.
- The repository is a finished example of what the Isaac Lab **template generator** produces, so its layout is the one to copy for your own projects.
- Task discovery works through an **entry point**: the project publishes its task package under the `isaaclab.tasks` group, the CLI imports it, and the import registers the tasks.

<aside class="sn-note" markdown="1">
**Entry point** — a name a package publishes in its install metadata. Other programs look it up by group name and load it, without knowing where the package lives.
</aside>

- Two task IDs come out of it: `IsaacTutorial-Place-Vial-SO101` (state observations, trained with PPO) and `IsaacTutorial-Place-Vial-SO101-Camera` (64×48 wrist RGB plus proprioception, distilled from the state policy).
- `presets=sim2real` adds the randomization used for transfer to the real robot. The state task is trained first because it becomes the teacher for the camera task.

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/004-tutorial-1-set-up-the-project/fig1.svg' | relative_url }}" alt="pyproject entry point, isaaclab CLI imports package, gym.register adds two task IDs"></div>
  <figcaption><strong>Figure 1.</strong> How a task from an external package reaches the CLI. Isaac Lab itself is never modified.</figcaption>
</figure>

## Code & config

| Item | Role |
| :--- | :--- |
| `uv sync` | Creates the environment and installs the tutorial, Isaac Lab and dependencies |
| `[project.entry-points."isaaclab.tasks"]` | Publishes the task package to the CLI |
| `isaaclab_tutorial = "isaaclab_tutorial.tasks"` | The entry itself; importing this module registers the tasks |
| `gym.register` | Maps a task ID to an environment class and its configs |
| `presets=newton_mjwarp` | Selects Newton + MJWarp as the physics backend |
| `presets=sim2real` | Turns on the randomization used for real-robot transfer |

The task simulates at 120 Hz with a decimation of 4, which sets the policy's control rate:

$$
f_{\text{control}} = \frac{f_{\text{sim}}}{\text{decimation}} = \frac{120\ \text{Hz}}{4} = 30\ \text{Hz}
$$

<aside class="sn-note" markdown="1">
**Decimation** — how many physics steps pass between two policy actions.
</aside>

## Connection to locomotion

### Robust quadruped locomotion
This is the standard way to keep an in-house locomotion task in its own package: declare the entry point and `isaaclab train --task <my-task>` works without forking Isaac Lab.

`presets=sim2real` plays the same role as domain randomization in locomotion training. Grouping friction, mass and gain randomization as EventTerms behind a preset that can be switched on from the command line is a pattern worth copying.

### Digital Twin
Physics backend choice (Newton/MJWarp vs. PhysX) changes contact behaviour. When terrain built from real scans is used in simulation, the same asset should be checked on both.

<div class="sn-callout" markdown="1">
**Note**

Code written for Isaac Lab 2.x (`./isaaclab.sh -p scripts/.../train.py`) moves to the shared `isaaclab` CLI in 3.0. See *Migrating to 3.0*.
</div>

## Try it

```bash
git clone https://github.com/isaac-sim/IsaacLabTutorial.git
cd IsaacLabTutorial
uv sync
uv run python -c "import importlib.metadata as m; print([e.name for e in m.entry_points(group='isaaclab.tasks')])"
```

<p class="sn-opt"><code>uv sync</code> install the project · <code>python -c "..."</code> run the quoted code directly · <code>group='isaaclab.tasks'</code> only list entries in this group. The output should include <code>isaaclab_tutorial</code>.</p>

```bash
grep -rn "gym.register" .
```

<p class="sn-opt"><code>grep</code> search text in files · <code>-r</code> include subfolders · <code>-n</code> show line numbers</p>

## Basics

<div class="sn-callout basics" markdown="1">
**What is a solver?**

**What:** the part of a simulator that answers "given these forces and contacts, where is everything at the next step?"

**Why it matters:** when a foot touches the ground, several contact forces act at once and have to be solved together. Different solvers trade accuracy for speed differently, which is why switching solvers can change how a policy behaves.

**Here:** the tutorial uses the MJWarp solver to step thousands of environments in parallel on the GPU.
</div>

A joint PD controller turns the gap between target and measured angle into torque; the solver then takes that torque and computes the next state:

$$
\tau = k_p\,(q^{*} - q) - k_d\,\dot q
$$

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Why doesn't this tutorial need the Isaac Sim app?</summary>

Physics runs on Newton with the MJWarp solver.

</details>

<details class="study-answer" markdown="1">
<summary>2. What lets <code>isaaclab train --task ...</code> find tasks from an external repo?</summary>

The `isaaclab.tasks` entry point in `pyproject.toml`. Importing the package registers the Gymnasium task IDs.

</details>

<details class="study-answer" markdown="1">
<summary>3. Why train the state task before the camera task?</summary>

The trained state policy is the teacher checkpoint used to distill the camera policy.

</details>

<details class="study-answer" markdown="1">
<summary>4. Why is no separate Isaac Lab checkout needed?</summary>

`pyproject.toml` pins Isaac Lab `release/3.0.0` as a dependency, so `uv sync` installs it.

</details>

<details class="study-answer" markdown="1">
<summary>5. What does the camera student actually observe?</summary>

Two stacked 64×48 wrist RGB frames plus noisy proprioception (joint readings, targets, previous action).

</details>

<details class="study-answer" markdown="1">
<summary>6. (Basics) With a 120 Hz simulation and decimation 8, what is the control rate?</summary>

15 Hz.

</details>
