---
layout: study-note
kind: doc
title: "Installation"
description: "System requirements, the recommended uv setup, and how to switch physics backends with one argument."
category: IsaacSim
section: Getting Started
page_no: 2
importance: 2
date: 2026-12-04
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/installation
related: [Locomotion]
thumbnail: assets/img/study/isaaclab/thumbs/002-installation.svg
permalink: /study/isaacsim_isaaclab/002-installation/
---

## Key ideas

- The recommended path is **uv**: clone the repo and prefix every command with `uv run`. uv creates and manages the Python environment for you.
- Requirements: Python 3.12, Ubuntu 22.04+ (x86_64 or aarch64) or Windows 11, and an NVIDIA GPU of Turing generation or newer.
- The driver must be at least 580.65.06 on Linux. That minimum comes from the PyTorch CUDA 13.0 build, not from Warp.

<aside class="sn-note" markdown="1">
**Driver vs. CUDA** — the driver lets the OS talk to the GPU; CUDA is the toolkit programs use to run code on it. Warp and PyTorch ship their own CUDA libraries, so only the driver has to be installed system-wide.
</aside>

- Warp 1.17 ships CUDA inside its wheels, so a separate CUDA Toolkit install is not needed.
- Isaac Sim 6.2 is optional (`--extra isaacsim`). Plan for 32 GB RAM and 16 GB VRAM if you add it. Headless Newton needs no RTX GPU.
- Other routes exist: the legacy `isaaclab.sh -i` installer, pip with Isaac Sim, the published `isaaclab` wheel, Docker profiles (`base`, `ros2`, `kitless`) and cloud workstations.

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/002-installation/fig1.svg' | relative_url }}" alt="Install layers: driver, Python with uv, Isaac Lab, optional extras"></div>
  <figcaption><strong>Figure 1.</strong> What actually has to be installed. Only the driver is system-wide; everything above it lives in the uv-managed environment.</figcaption>
</figure>

## Code & config

| Item | Role |
| :--- | :--- |
| `physics=newton_mjwarp` | Newton with the MJWarp solver (default, no Isaac Sim) |
| `physics=ovphysx` | Standalone PhysX; needs `--extra ovphysx` |
| `physics=isaacsim_physx` | PhysX via Isaac Sim; needs `--extra isaacsim` |
| `--viz newton_gl` / `viser` / `rerun` / `kit` | Which viewer to open (`viser` works in a browser, good for remote servers) |
| `--extra all` | Curated set of extras (RL libraries, viewers); excludes Isaac Sim |
| `OMNI_KIT_ACCEPT_EULA=yes` | Accepts the Omniverse EULA for non-interactive runs |

## Connection to locomotion

### Robust quadruped locomotion
On a remote training server, the combination that matters is headless Newton plus `--viz viser` for an occasional look in the browser. Being able to rerun the same task with `physics=isaacsim_physx` gives a second physics engine to test a locomotion policy against before deployment.

## Try it

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct physics=newton_mjwarp
```

<p class="sn-opt"><code>--rl_library rsl_rl</code> train with RSL-RL · <code>--task</code> which registered task to run · <code>physics=newton_mjwarp</code> use Newton with MJWarp</p>

```bash
nvidia-smi
```

<p class="sn-opt">Prints the driver version (top right), each GPU, its memory use and the processes on it. Check the driver is ≥ 580.65.06.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Virtual environments and uv**

**What:** a virtual environment is a private folder of Python packages for one project, so two projects can use different versions without clashing.

**Why it matters:** Isaac Lab pins exact versions of PyTorch, Warp and friends. Installing them into your system Python would break other tools.

**Here:** `uv run` creates that private environment on first use and runs every command inside it, so you never have to activate anything by hand.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Do you need to install the CUDA Toolkit separately?</summary>

No. Warp and PyTorch bundle the CUDA libraries they need; only a recent NVIDIA driver is required.

</details>

<details class="study-answer" markdown="1">
<summary>2. What sets the minimum driver version?</summary>

The PyTorch CUDA 13.0 build (580.65.06+ on Linux).

</details>

<details class="study-answer" markdown="1">
<summary>3. How do you switch the same task from Newton to Isaac Sim PhysX?</summary>

Add `--extra isaacsim` to `uv run` and pass `physics=isaacsim_physx`.

</details>

<details class="study-answer" markdown="1">
<summary>4. Which viewer is suited to a remote server?</summary>

`viser`, which is web-based.

</details>

<details class="study-answer" markdown="1">
<summary>5. (Basics) Why not install Isaac Lab's packages into the system Python?</summary>

Its pinned versions would clash with other projects; a per-project virtual environment keeps them isolated.

</details>
