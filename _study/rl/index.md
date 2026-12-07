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

## 강건 사족보행 논문

주말마다 강건 사족보행의 영향력 큰 논문을 한 편씩 읽는다.
토요일에 **문제 · 아이디어 · 방법**, 일요일에 **실험 · 한계 · Isaac Lab에서 재현하려면**을 같은 페이지에 이어서 쓴다.
