---
layout: study-note
kind: doc
title: "Tutorial 3. Physical progress and resets"
description: "A reset curriculum over eight physically validated phases lets the policy practise every stage of a long-horizon task, while progress flags rise only on physical evidence and play always starts from home."
category: IsaacSim
section: Tutorial
page_no: 8
importance: 8
date: 2026-12-12
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#physical-progress-and-resets
related: [Locomotion, Digital Twin]
thumbnail: assets/img/study/isaaclab/thumbs/008-tutorial-3-physical-progress-and-resets.svg
permalink: /study/isaacsim_isaaclab/008-tutorial-3-physical-progress-and-resets/
---

## Key ideas

- **Problem:** if every episode starts from the initial pose on the desk, a long-horizon task (grasp → lift → carry → insert → release) is hard to learn, because the policy almost never gets to experience the later stages such as insertion.
- **Fix:** a dataset of **physically validated reset states** is prepared in advance for eight phases and reused: home, pregrasp, grasp, lift, reorient, transport, insert, release.
- During training these phases are sampled as a **reset curriculum**. Observations, actions, rewards and termination conditions are **the same** whatever the phase.
- Progress flags rise **only on physical evidence**. Example: "grasped" is set only when the vial is off the desk and both jaws are in contact.
- `play` (interactive replay) always starts from phase 0 (home). The final policy has to do the whole task from start to finish.
- Relevant files: `mdp/terminations.py` (physical success checks) and `reset/curriculum.py` (reset distribution).

<aside class="sn-note" markdown="1">
**Reset curriculum** — an ordinary curriculum gradually raises *task difficulty* (e.g. stair height). A reset curriculum mixes *where episodes start*: some environments start already holding the vial, some just before insertion, so experience of the later stages exists from the beginning. Only the start state changes; the MDP does not, so one network learns "the next move from any stage".
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/isaaclab/008-tutorial-3-physical-progress-and-resets/fig1.svg' | relative_url }}" alt="Eight reset phases from home to release; the reset curriculum samples a start phase; the MDP is the same for every phase; play always starts from home"></div>
  <figcaption><strong>Figure 1.</strong> Eight validated start phases feed one unchanged MDP. Evaluation with <code>play</code> always starts from home.</figcaption>
</figure>

## Components

| Item | Input | Output | Example |
| :--- | :--- | :--- | :--- |
| reset dataset (`assets/`) | — | validated poses per phase | phase `grasp`: joints `[0.10,-0.70,0.95,0.30,0.00,0.05]` rad + vial pose [frame_id=env_origin → child=vial] pos `(0.25,0.03,0.07)` m, quat (w,x,y,z) `(1,0,0,0)` (generic values) |
| `reset/curriculum.py` | training progress | phase probabilities for each env being reset | e.g. `[home 0.3, pregrasp 0.1, …, insert 0.1]` (generic) |
| progress-flag computation | jaw contact `(N,2)` bool, vial height [frame_id=world → child=vial] z [m] | `grasped (N,)` bool | jaws `[1,1]` and z > desk + margin → `True` |
| success check in `mdp/terminations.py` | vial position [frame_id=rack → child=vial], released or not | `success (N,)` bool | inside a hole and jaw open → `True` |

The documentation gives no phase probabilities, poses or thresholds, so all numbers above are generic examples. To check:

```bash
grep -n "phase\|prob" src/isaaclab_tutorial/tasks/place_vial/reset/curriculum.py
```

## Connection to locomotion

### Robust quadruped locomotion
Mixing **hard start states** into resets (fallen over, halfway up stairs, just after slipping) follows the same principle. Fall recovery in Hwangbo 2019 also started from random poses, including upside down. Rudin 2021's terrain curriculum works on *difficulty*, this one works on *start state*, so the two can be combined.

"**Raise flags only on physical evidence**" is the same as deciding foot contact from a contact-sensor force threshold in locomotion. Using simulator-internal flags directly cannot be reproduced on hardware.

"Play starts from phase 0" is an evaluation rule: measuring performance from the helpful start states used in training overestimates real-world performance.

### Digital Twin
Robot states extracted from real logs (rosbag) could be fed into the reset dataset, so training starts from difficult situations the robot actually encountered (inferred).

## Try it

Find the phase names and the success-check functions:

```bash
grep -rn -E "pregrasp|transport|release" src/isaaclab_tutorial/tasks/place_vial/reset/ | head -n 20
grep -n "def " src/isaaclab_tutorial/tasks/place_vial/mdp/terminations.py
```

<p class="sn-opt">The second command lists the check functions, e.g. <code>12:def vial_placed(env, …):</code> (name is illustrative).</p>

Confirm that `play` starts from phase 0:

```bash
uv run isaaclab play --task IsaacTutorial-Place-Vial-SO101 --checkpoint latest --num_envs 4 --viz newton_gl
```

<p class="sn-opt"><code>--checkpoint latest</code> load the newest trained policy · <code>--num_envs 4</code> four environments. All four arms should start in the home pose.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**Episode, reset, termination**

**What:** an episode is "one round of the game", termination is "game over or level cleared", and reset is "deciding where the next round starts".

**Why it matters:** thousands of environments finish at different moments. Restarting only the ones that finished is the basis of GPU-parallel training.

**Here:** when a finished environment is reset, the curriculum picks one of the eight phases and restarts it from that pose. In `play` it is always home.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. Name the eight reset phases in order.</summary>

home, pregrasp, grasp, lift, reorient, transport, insert, release.

</details>

<details class="study-answer" markdown="1">
<summary>2. Which four things do <em>not</em> change when the phase changes?</summary>

Observations, actions, rewards and termination conditions.

</details>

<details class="study-answer" markdown="1">
<summary>3. What is an example of the physical condition that sets the "grasped" flag?</summary>

The vial is off the desk and both jaws are in contact.

</details>

<details class="study-answer" markdown="1">
<summary>4. Which phase does <code>play</code> start from, and why?</summary>

Phase 0 (home), to see whether the final policy can do the whole task.

</details>

<details class="study-answer" markdown="1">
<summary>5. Which files hold the success checks and the reset distribution?</summary>

`mdp/terminations.py` and `reset/curriculum.py`.

</details>

<details class="study-answer" markdown="1">
<summary>6. (Basics) Why should only finished environments be reset in parallel training?</summary>

So experience from environments still running is not cut off, and no time is wasted waiting for every environment to finish (inferred).

</details>

## References

- [Isaac Lab tutorial — Physical progress and resets](https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#physical-progress-and-resets)
