---
layout: study-chapter
title: "PPO: Actor-Critic, Clipping, and Parallel Training"
description: "PPO의 probability ratio, advantage, clipped objective, Actor-Critic 학습과 병렬 rollout을 예제로 이해한다."
importance: 1
permalink: /study/rl/ppo/
---

> **Goal:** PPO가 무엇을 최적화하는지 설명하고, probability ratio와 advantage의 부호에 따라
> clipping이 어느 방향에서 작동하는지 직접 계산할 수 있다. Actor와 Critic의 gradient 관계,
> 병렬 환경에서 rollout을 모으고 mini-batch로 학습하는 과정까지 연결한다.

---

## 1. PPO는 어디에 속하는가?

PPO(Proximal Policy Optimization)는 **강화학습 알고리즘**이다. 조금 더 정확히는
policy gradient와 Actor-Critic 구조를 사용하는 on-policy 알고리즘이다.

사족보행 연구에서 자주 함께 등장하지만 다음 개념은 서로 같은 것이 아니다.

| 분야 | 핵심 질문 | 대표 출력 |
| :--- | :--- | :--- |
| SLAM / State Estimation | 로봇이 어디에 있고 주변은 어떻게 생겼는가? | pose, velocity, map |
| Reinforcement Learning | 어떤 행동이 장기 reward를 크게 만드는가? | learned policy |
| Locomotion Control | 로봇의 몸과 다리를 어떻게 안정적으로 움직일 것인가? | joint target, torque |

강화학습은 문제를 푸는 **학습 방법론**이고, locomotion control은 해결하려는 **제어 문제**다.
따라서 PPO로 locomotion policy를 학습할 수 있지만, 모든 locomotion controller가 PPO를 쓰는
것은 아니다.

```text
SLAM / State Estimation ── pose, velocity ──┐
                                            ▼
Navigation ── desired velocity ──> Locomotion Policy ──> Joint Targets
                                            ▲
                                  PPO로 policy를 학습
```

---

## 2. 강화학습의 기본 구성요소

| 용어 | 의미 | 사족보행 예시 |
| :--- | :--- | :--- |
| State (s_t) | 환경을 완전히 기술하는 상태 | base pose, joint state, terrain 전체 정보 |
| Observation (o_t) | policy가 실제로 받는 관측 | IMU, joint angle/velocity, command |
| Action (a_t) | policy가 선택하는 행동 | joint position target 또는 torque |
| Reward (r_t) | 행동을 평가하는 스칼라 | 속도 추종, 자세 안정, 에너지 패널티 |
| Policy $\pi_\theta(a\mid s)$ | 상태에서 행동을 고르는 규칙 | Actor neural network |
| Return $R_t$ | 미래 reward의 할인 누적합 | $\sum_{k=0}^{\infty}\gamma^k r_{t+k}$ |
| Value $V_\phi(s_t)$ | 현재 상태에서 기대되는 return | Critic의 출력 |
| Advantage $A_t$ | 그 상태의 평균보다 행동이 얼마나 좋았는가 | return과 value의 차이 |

기본 목표는 기대 return을 최대화하는 것이다.

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}
\left[\sum_{t=0}^{T-1}\gamma^t r_t\right]
$$

PPO의 `Proximal`은 policy를 한 번에 너무 멀리 바꾸지 않고, 이전 policy 근처에서 안정적으로
업데이트한다는 뜻이다. PPO는 neural network의 종류가 아니다. Actor는 MLP, CNN, RNN,
Transformer 등으로 구현할 수 있고, Adam은 그 network parameter를 갱신하는 optimizer다.

---

## 3. Actor-Critic 구조

### 3.1 Actor

Actor는 policy $\pi_\theta(a_t\mid s_t)$를 표현한다. 연속 제어에서는 흔히 action의 평균과
표준편차를 출력하고 Gaussian distribution에서 action을 sampling한다.

```text
Observation ──> Actor ──> action distribution ──> Action
                          μ(s), σ(s)
```

Actor의 학습 목표는 좋은 행동의 확률은 높이고, 나쁜 행동의 확률은 낮추는 것이다. PPO에서는
clipped surrogate objective를 사용하며, 구현에서는 최대화 문제를 최소화 문제로 바꾸기 위해
음수를 붙인 Actor loss를 사용한다.

### 3.2 Critic

Critic은 value function $V_\phi(s_t)$를 근사한다. 즉, 현재 상태에서 앞으로 얻을 누적 reward를
예측한다.

$$
L_{\text{critic}}(\phi)
=\mathbb{E}_t\left[(V_\phi(s_t)-\hat R_t)^2\right]
$$

일반적으로 RMSE가 아니라 **MSE loss**를 사용한다. 둘 다 오차를 측정하지만 MSE가 PPO 구현에서
더 일반적이며, 제곱근이 없으므로 gradient도 다르다.

### 3.3 Actor와 Critic은 어떻게 연결되는가?

가장 단순한 advantage estimate는 다음과 같다.

$$
\hat A_t=\hat R_t-V_\phi(s_t)
$$

```text
Simulation Rollout
  observation, action, reward, next observation
                    │
                    ▼
          Critic: Vφ(s_t)
                    │
                    ▼
    Advantage: Â_t = R̂_t - Vφ(s_t)
              │                 │
              ▼                 ▼
       Actor PPO loss      Critic MSE loss
              │                 │
        backprop θ          backprop φ
```

Actor가 Critic의 backpropagation을 간접적으로 받는 것은 아니다.

- Critic의 value prediction이 advantage 계산에 들어가 Actor의 학습 방향에 영향을 준다.
- Actor와 Critic은 각각 자신의 loss로 직접 backpropagation한다.
- Actor loss를 계산할 때 advantage는 일반적으로 `detach()`하여 상수로 취급한다.
- 따라서 Actor loss의 gradient가 advantage를 거쳐 Critic으로 흘러가지는 않는다.
- 두 network가 일부 layer를 공유한다면 공유 parameter에는 두 loss의 gradient가 모두 영향을 줄 수 있다.

---

## 4. Probability ratio

rollout은 update 전 policy인 $\pi_{\theta_{\text{old}}}$로 수집한다. 같은 state-action pair에 대해
새 policy와 old policy가 부여하는 확률을 비교한다.

$$
r_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
       {\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
$$

| Ratio | 의미 |
| :---: | :--- |
| $r_t=1$ | action의 확률이 그대로다. |
| $r_t>1$ | 새 policy가 그 action의 확률을 높였다. |
| $r_t<1$ | 새 policy가 그 action의 확률을 낮췄다. |

구현에서는 작은 확률을 직접 나누기보다 log probability 차이를 사용한다.

```python
ratio = torch.exp(new_log_probs - old_log_probs)
```

기본 policy-gradient surrogate는 $r_t\hat A_t$다. Advantage가 양수라면 ratio를 키우는 것이,
음수라면 ratio를 줄이는 것이 목적함수를 개선한다. 하지만 제약이 없으면 한 update에서 policy가
지나치게 크게 변해 학습이 불안정해질 수 있다.

---

## 5. PPO clipped surrogate objective

$\epsilon=0.2$라면 ratio의 clip 범위는 $[0.8,1.2]$다.

$$
\operatorname{clip}(r_t,0.8,1.2)=
\begin{cases}
0.8 & r_t<0.8 \\
r_t & 0.8\le r_t\le1.2 \\
1.2 & r_t>1.2
\end{cases}
$$

그러나 PPO는 clip 결과를 단독으로 쓰지 않는다.

$$
L^{\text{CLIP}}(\theta)
=\mathbb{E}_t\left[
\min\left(
r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right]
$$

핵심은 `clip()`뿐 아니라 바깥의 `min()`이다. 어느 쪽에서 평평해지는지는 advantage의 부호에
따라 달라진다.

### 5.1 Advantage가 양수일 때: $\hat A_t=+1$

평균보다 좋은 action이므로 Actor는 그 action의 확률을 높이고 싶다.

| $r_t$ | $r_t\hat A_t$ | clipped term | 최종 `min` |
| :---: | :---: | :---: | :---: |
| 0.5 | 0.5 | 0.8 | **0.5** |
| 0.8 | 0.8 | 0.8 | **0.8** |
| 1.0 | 1.0 | 1.0 | **1.0** |
| 1.2 | 1.2 | 1.2 | **1.2** |
| 1.5 | 1.5 | 1.2 | **1.2** |

$r_t=0.5$에서 `clip()`은 0.8을 반환하지만, 최종 결과는
$\min(0.5,0.8)=0.5$다. 따라서 아래쪽에서는 objective가 평평해지지 않는다.
반면 $r_t>1.2$에서는 좋은 action의 확률을 이미 많이 높였으므로 추가적인 증가에 대한
보상이 제한된다.

```text
A > 0

objective
   ^                 ───────── clipped plateau
   |               /
   |             /
   |___________/________________> probability ratio
              0.8  1.0  1.2
```

### 5.2 Advantage가 음수일 때: $\hat A_t=-1$

평균보다 나쁜 action이므로 Actor는 그 action의 확률을 낮추고 싶다.

| $r_t$ | $r_t\hat A_t$ | clipped term | 최종 `min` |
| :---: | :---: | :---: | :---: |
| 0.5 | -0.5 | -0.8 | **-0.8** |
| 0.8 | -0.8 | -0.8 | **-0.8** |
| 1.0 | -1.0 | -1.0 | **-1.0** |
| 1.2 | -1.2 | -1.2 | **-1.2** |
| 1.5 | -1.5 | -1.2 | **-1.5** |

이번에는 $r_t=0.5$에서 $\min(-0.5,-0.8)=-0.8$이므로 아래쪽에서 clipping 효과가
나타난다. 나쁜 action의 확률을 이미 많이 낮췄으므로 추가 감소에 대한 개선 효과를 제한한다.

```text
A < 0

objective
   ^
   |─────────
   |         \
   |           \
   |_____________\______________> probability ratio
              0.8  1.0  1.2
```

### 5.3 왜 양쪽을 항상 0.8~1.2로 고정하지 않는가?

PPO의 목적은 ratio 자체를 항상 0.8과 1.2 사이에 가두는 것이 아니다. 현재 sample의 advantage가
가리키는 **개선 방향으로 너무 멀리 가서 얻는 추가 이득**을 없애는 것이다.

| Advantage | 개선 방향 | clipping이 개선 효과를 제한하는 영역 |
| :---: | :--- | :--- |
| $\hat A_t>0$ | 좋은 action의 확률 증가 | $r_t>1+\epsilon$ |
| $\hat A_t<0$ | 나쁜 action의 확률 감소 | $r_t<1-\epsilon$ |

반대 방향의 변화는 objective에서 계속 불리하게 평가된다. 한 sample이 plateau에 들어가 gradient가
0이 되더라도, 실제 PPO는 많은 sample의 loss를 평균하므로 전체 neural network update가 반드시
멈추는 것은 아니다.

> **중요:** clipping은 parameter update의 크기나 실제 KL divergence를 엄밀히 제한하는 hard
> constraint가 아니다. sampled action에 대한 surrogate objective의 개선 이득을 잘라내는 장치다.

---

## 6. Actor와 Critic의 PyTorch 예제

다음 코드는 clipping, detach, 두 개의 loss와 독립적인 backpropagation을 보여주는 최소 예제다.
GAE, entropy bonus, mini-batch, value clipping 등은 의도적으로 생략했다.

```python
# Critic: current states의 value 예측
values = critic(states)

# 간단한 advantage 예시
# Actor loss에서 Critic 쪽으로 gradient가 흐르지 않게 detach한다.
advantages = (returns - values).detach()

# Actor: rollout 때 선택했던 action의 새 log probability
new_log_probs = actor.get_log_prob(states, actions)
ratio = torch.exp(new_log_probs - old_log_probs)

surrogate1 = ratio * advantages
surrogate2 = torch.clamp(ratio, 0.8, 1.2) * advantages

# L^CLIP은 최대화 대상이므로 optimizer용 loss에는 음수를 붙인다.
actor_loss = -torch.min(surrogate1, surrogate2).mean()

# Critic은 return target에 대한 MSE로 학습한다.
critic_loss = ((values - returns) ** 2).mean()

# 각각 자신의 loss로 backpropagation한다.
actor_optimizer.zero_grad()
actor_loss.backward()
actor_optimizer.step()

critic_optimizer.zero_grad()
critic_loss.backward()
critic_optimizer.step()
```

이 예제에서 꼭 확인할 부분은 다음과 같다.

1. `old_log_probs`는 rollout을 만든 old policy에서 계산해 고정한 값이다.
2. `new_log_probs`에는 현재 Actor parameter에 대한 gradient가 있다.
3. `advantages.detach()` 때문에 Actor loss가 Critic을 update하지 않는다.
4. Actor와 Critic은 각자의 optimizer와 loss로 update된다.
5. shared backbone을 사용한다면 두 번의 backward와 optimizer 순서를 별도로 설계해야 한다.

---

## 7. 실제 PPO 학습 순서

```text
1. old policy로 N개 환경에서 rollout 수집
2. reward와 value로 return / advantage 계산
3. rollout data를 shuffle하여 mini-batch 구성
4. 같은 rollout을 여러 epoch 재사용
5. Actor: clipped surrogate loss로 update
6. Critic: value loss로 update
7. entropy bonus로 exploration 유지
8. update된 policy로 다음 rollout 수집
```

일반적인 전체 loss는 구현에 따라 다음 항들을 조합한다.

$$
L_{\text{total}}
=L_{\text{actor}}+c_vL_{\text{value}}-c_eH(\pi_\theta)
$$

- $L_{\text{actor}}=-L^{\text{CLIP}}$: clipped objective를 최대화하기 위한 loss
- $L_{\text{value}}$: Critic의 value prediction error
- $H(\pi_\theta)$: exploration을 장려하는 policy entropy
- $c_v,c_e$: value와 entropy 항의 가중치

Advantage는 단순한 Monte Carlo return 차이 대신 GAE(Generalized Advantage Estimation)로 계산하는
경우가 많다. GAE, value clipping, advantage normalization, early stopping 기준은 다음 단계에서
별도로 다룬다.

---

## 8. 병렬 환경 학습

사족보행 simulation에서는 서로 독립적인 많은 robot environment가 **하나의 shared policy**로
동시에 action을 계산하고 경험을 모은다.

```text
env 1 ─┐
env 2 ─┤
env 3 ─┤ observations ─> Shared Actor ─> batched actions
  ...  │                                    │
env N ─┘<──────── next state, reward ───────┘
                    │
                    ▼
              Rollout Buffer
                    │
          return / GAE / mini-batch
                    │
                    ▼
                 PPO Update
```

병렬 학습에서 environment마다 별도의 policy를 학습하는 것이 아니다. 모든 environment가 같은
Actor와 Critic parameter를 공유하고, 서로 다른 초기 상태·terrain·randomization에서 다양한
trajectory를 제공한다.

환경 수가 $N$, environment마다 한 update 전에 모으는 step 수가 $T$라면 rollout batch에는
보통 $N\times T$개의 transition이 들어간다.

```python
# 개념적인 tensor shape
observations.shape  # [num_envs, obs_dim]
actions.shape       # [num_envs, action_dim]
rewards.shape       # [num_envs]

# T step 수집 후
rollout_obs.shape   # [T, num_envs, obs_dim]

# PPO mini-batch를 만들 때
flat_obs = rollout_obs.reshape(T * num_envs, obs_dim)
```

GPU 기반 simulator는 physics simulation과 policy inference를 batch로 수행하여 많은 경험을 빠르게
모을 수 있다. 병렬화가 PPO의 objective를 바꾸는 것은 아니며, rollout을 생성하는 throughput과
state distribution의 다양성을 키운다.

### 8.1 Parallel rollout과 mini-batch의 차이

- **Parallel environment:** 서로 다른 simulation에서 같은 시간에 경험을 생성한다.
- **Rollout batch:** policy update 전에 모은 전체 on-policy 경험이다.
- **Mini-batch:** rollout batch를 섞어서 optimizer에 나누어 넣는 작은 묶음이다.
- **Epoch:** 같은 rollout batch를 다시 섞어 여러 번 학습하는 한 순환이다.

PPO는 on-policy이므로 update 후 너무 오래된 rollout을 계속 재사용하지 않는다. 일정 수의 epoch가
끝나면 새 policy로 다시 경험을 수집한다.

---

## 9. 사족보행 locomotion에 적용하기

| 구성요소 | 예시 |
| :--- | :--- |
| Observation | base angular velocity, gravity projection, joint position/velocity, previous action, velocity command |
| Action | joint position offset 또는 target |
| Positive reward | commanded linear/angular velocity tracking, stable base height |
| Penalty | torque, energy, joint acceleration, slip, collision, action rate |
| Randomization | mass, friction, motor strength, sensor noise, latency, terrain |

```text
Velocity Command + Proprioception
                │
                ▼
       PPO-trained Actor
                │
        Joint Position Targets
                │
                ▼
        Joint PD Controller
                │
                ▼
         Motor / Robot Body
                │
                └── IMU and joint feedback ──> next observation
```

학습 시 Actor가 바로 motor torque를 출력할 수도 있지만, 많은 구조에서는 policy가 joint target을
출력하고 저수준 PD controller가 torque를 계산한다. 이 선택은 action space, control frequency,
sim-to-real transfer와 직접 연결된다.

SLAM은 이 locomotion policy를 대신하지 않는다. SLAM이나 state estimator가 제공한 pose와 velocity,
navigation이 만든 desired velocity command가 locomotion 계층으로 들어가고, locomotion policy가
이를 실제 joint motion으로 바꾼다.

---

## 10. 자주 하는 오해

### “Ratio는 항상 0.8~1.2 안에 있어야 한다”

아니다. ratio 자체가 범위 밖에 있을 수 있다. PPO는 unclipped term과 clipped term 중 작은 값을
선택하여 개선 방향의 추가 이득을 제한한다.

### “Actor는 Critic loss의 gradient로 간접 학습된다”

아니다. Actor는 Actor loss로 직접 학습된다. Critic은 advantage 값을 통해 Actor의 학습 방향에
간접적으로 영향을 주지만, 일반적인 구현에서는 advantage를 detach한다.

### “Critic은 RMSE로 학습한다”

보통 value target에 대한 MSE를 사용한다. 특정 구현이 다른 loss를 쓸 수 있으므로 실제 코드를
확인해야 한다.

### “한 sample이 clipped되면 전체 update가 멈춘다”

아니다. loss는 많은 sample에 대해 평균되며 다른 sample은 여전히 gradient를 제공할 수 있다.

### “병렬 환경마다 서로 다른 policy가 있다”

아니다. 일반적인 massively parallel training에서는 하나의 shared policy가 batch observation을
처리하고 모든 환경의 경험을 합쳐 학습한다.

---

## 11. 직접 계산해 보는 예제

### 예제 1: Positive advantage

$\hat A=2$, $r=1.5$, $\epsilon=0.2$일 때:

$$
r\hat A=1.5\times2=3.0
$$

$$
\operatorname{clip}(1.5,0.8,1.2)\hat A=1.2\times2=2.4
$$

$$
\min(3.0,2.4)=2.4
$$

좋은 action의 확률을 너무 많이 높여서 추가 이득이 잘린다.

### 예제 2: Negative advantage

$\hat A=-2$, $r=0.5$, $\epsilon=0.2$일 때:

$$
r\hat A=0.5\times(-2)=-1.0
$$

$$
\operatorname{clip}(0.5,0.8,1.2)\hat A=0.8\times(-2)=-1.6
$$

$$
\min(-1.0,-1.6)=-1.6
$$

나쁜 action의 확률을 너무 많이 낮춘 방향이므로 아래쪽에서 clipping 효과가 나타난다.

### 예제 3: 확률에서 ratio 계산

old policy가 action에 0.20, new policy가 0.24의 probability density를 부여했다면:

$$
r=\frac{0.24}{0.20}=1.2
$$

같은 action에 대한 상대 확률이 20% 증가했다. 연속 action의 Gaussian policy에서는 이것이 전체
분포의 확률이 아니라 **rollout에서 실제 선택된 action의 probability density ratio**라는 점에
주의한다.

---

## 12. Check questions

### Q1. 왜 $\hat A>0$일 때 $r<0.8$에서는 objective가 평평하지 않은가?

<details class="study-answer" markdown="1">
<summary>Show answer and key points</summary>

$\hat A>0$이면 $r=0.5$에서 unclipped term은 0.5, clipped term은 0.8이다.
PPO는 둘 중 작은 값인 0.5를 선택한다. 좋은 action의 확률을 낮춘 변화는 개선이 아니므로,
그 불리함을 clipping으로 제거하지 않는다.

</details>

### Q2. 왜 $\hat A<0$일 때 clipping 방향이 반대가 되는가?

<details class="study-answer" markdown="1">
<summary>Show answer and key points</summary>

음수를 곱하면 대소관계가 뒤집힌다. $r=0.5,\hat A=-1$이면 두 term은 -0.5와 -0.8이고,
`min`은 -0.8을 선택한다. 나쁜 action의 확률을 과도하게 낮춰 얻는 추가 개선을 제한하는 것이다.

</details>

### Q3. Actor와 Critic은 독립적인가, 연결되어 있는가?

<details class="study-answer" markdown="1">
<summary>Show answer and key points</summary>

각자의 loss와 backpropagation을 사용한다는 의미에서는 분리되어 있다. 하지만 Critic의 value가
advantage 계산에 들어가므로 학습 신호는 연결된다. 일반적인 Actor update에서는 advantage를
detach하여 Actor gradient가 Critic으로 역전파되지 않게 한다.

</details>

### Q4. 병렬 환경을 늘리면 무엇이 달라지는가?

<details class="study-answer" markdown="1">
<summary>Show answer and key points</summary>

같은 wall-clock time에 더 많은 transition과 다양한 상태를 수집할 수 있다. shared Actor와 Critic의
objective 자체가 바뀌는 것은 아니다. 환경 수를 늘리면 rollout batch size, memory 사용량,
mini-batch 구성과 update-to-data 비율도 함께 점검해야 한다.

</details>

---

## 13. 다음 학습 항목

1. GAE의 $\gamma$와 $\lambda$가 bias-variance trade-off에 미치는 영향
2. Value clipping과 explained variance
3. Entropy coefficient와 exploration collapse
4. PPO epoch 수, mini-batch 수, target KL의 관계
5. Reward design과 observation/action normalization
6. GPU parallel simulation, domain randomization, sim-to-real
7. Learned locomotion과 MPC/WBC 기반 locomotion의 비교
