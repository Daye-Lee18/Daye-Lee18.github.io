---
layout: study-topic
title: Reinforcement Learning
description: Reinforcement learning theory, PPO, and robot policy learning.
permalink: /study/rl/
topic_index: true
---

이 섹션은 강화학습의 개념을 로봇 policy learning과 연결해서 정리한다.
SLAM이 pose와 map을 추정하는 문제라면, 강화학습은 reward를 최대화하는 행동 policy를
경험으로 학습하는 방법론이다. PPO는 사족보행 locomotion policy를 학습할 때 널리 쓰이는
policy-gradient 계열 알고리즘이다.

```text
Reinforcement Learning
    └── Actor-Critic
          └── PPO
                └── Parallel simulation training
                      └── Learned locomotion policy
```
