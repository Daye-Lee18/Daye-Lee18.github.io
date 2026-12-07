---
layout: study-chapter
title: "005 · Tutorial 2 — Tour the project"
description: "IsaacLabTutorial 저장소의 폴더 구조와, 태스크가 Gymnasium에 등록되어 isaaclab train으로 바로 실행되는 원리."
category: IsaacSim
importance: 5
date: 2026-12-07
source_url: https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#2-tour-the-project
permalink: /study/isaacsim_isaaclab/005-tutorial-2-tour-the-project/
---

> **원문:** [Tutorial · 2. Tour the project](https://docs.nvidia.com/isaaclab/isaac-lab/tutorial#2-tour-the-project)
> · **읽은 날:** 2026-12-07 (월) · **진도:** 5 / 133

---

## 1. 핵심 개념

- 튜토리얼 저장소(IsaacLabTutorial)는 **여러 로봇이 같이 쓰는 태스크 로직**과 **SO-101(튜토리얼에 쓰는 작은 로봇 팔) 전용 설정**을 폴더로 나눠 둔다.
- 태스크 로직은 `tasks/place_vial/mdp/`에 모여 있다. 관측·보상·종료 조건·이벤트(리셋 때 무작위로 바꾸는 것)가 여기 있다.
- 로봇별 설정은 `tasks/place_vial/config/so101/`에 있다. 로봇을 바꾸려면 `so101` 옆에 같은 모양의 폴더를 하나 더 만들고 `mdp/`는 그대로 쓴다.
- 문제 자체가 다르면(예: 집기 대신 문 열기) `place_vial` 옆에 새 태스크 폴더를 만든다.
- `pyproject.toml`(파이썬 패키지 정보 파일)에 **entry point**(다른 프로그램이 이 패키지를 찾게 하는 표지판)를 적어 두면, Isaac Lab이 실행될 때 이 패키지를 스스로 찾아 import한다.
- import되는 순간 `gym.register`(태스크 이름을 환경 클래스에 연결)가 실행되어 태스크 ID 두 개가 생긴다. 그래서 프로젝트 안에 따로 실행 스크립트를 두지 않아도 `isaaclab train`, `play`, `benchmark`가 그대로 동작한다.

> **개념 설명 — 태스크 ID와 등록(register)**
> `isaaclab train --task IsaacTutorial-Place-Vial-SO101`처럼 이름만 넘겨도 학습이 시작되는 건,
> 그 이름이 미리 "어떤 환경 클래스 + 어떤 설정 + 어떤 학습 설정"의 묶음으로 등록되어 있기 때문이다.
> 등록은 전화번호부에 이름과 번호를 적어 두는 것과 같다. 등록이 안 되어 있으면 이름을 불러도 아무도 받지 않는다(`NameNotFound` 같은 오류).

## 2. 주요 코드 · 클래스 · 설정

| 이름 | 역할 |
| :--- | :--- |
| `pyproject.toml`의 `isaaclab.tasks` entry point | 키 `isaaclab_tutorial` → `isaaclab_tutorial.tasks`. Isaac Lab이 태스크 패키지를 찾는 입구 |
| `config/so101/__init__.py` | `gym.register`로 태스크 ID 2개를 등록하는 파일 |
| `IsaacTutorial-Place-Vial-SO101` | 상태(관절 값 등) 관측 태스크. PPO(정책을 조금씩 고쳐 가는 강화학습 방법)로 학습 |
| `IsaacTutorial-Place-Vial-SO101-Camera` | 손목 카메라 64×48 RGB + 몸 감각 관측 태스크. 학습된 상태 정책을 따라 하도록 증류 |
| `isaaclab.envs:ManagerBasedRLEnv` | 첫 번째 태스크가 연결되는 범용 환경 클래스. 관측·보상을 "매니저"가 모아서 처리 |
| `SO101VialEnvCfg` | 상태 태스크 전체 설정(`env_cfg_entry_point`) |
| `SO101VialCameraEnvCfg` | 상태 태스크 설정을 상속하고 손목 카메라만 더한 설정 |
| `SO101SceneCfg` | 장면(로봇·책상·바이알·랙) 설정 |
| `SO101StatePPORunnerCfg` | rsl_rl(ETH가 만든 사족보행용 강화학습 라이브러리)의 기본 PPO 설정 |
| `sim2real` 프리셋 | 실로봇 이전용 무작위화를 켜는 옵션 묶음 |

폴더 구조 요약:

```text
IsaacLabTutorial/
├── pyproject.toml              패키지 정보 + 태스크 발견용 entry point
├── docs/SIM2REAL.md            실로봇 학습·배포
├── src/isaaclab_tutorial/
│   ├── assets/                 작업대 에셋, 리셋 자세 데이터
│   ├── tasks/place_vial/
│   │   ├── mdp/                관측·보상·종료·이벤트·태스크 기하
│   │   ├── reset/              리셋 데이터 형식, curriculum, 생성기
│   │   └── config/so101/       등록, 상태/카메라 태스크 설정, agents/
│   └── utils/                  평가, 정책 내보내기, 실로봇 스크립트
└── tests/                      동작·설정 테스트
```

## 3. 내 업무와의 연결

**강건 사족보행** — 우리 사족보행 프로젝트도 같은 구조로 두면 된다.
`tasks/locomotion/mdp/`에 속도 추종 보상·지형 curriculum(쉬운 지형부터 어려운 지형으로 올리는 순서)·관측 노이즈를 두고,
`config/vision60/`과 `config/anymal_c/`를 형제 폴더로 두면 같은 MDP로 로봇만 바꿔 비교할 수 있다.
상태 태스크 → 카메라 태스크로 증류하는 구조는, 나중에 정확한 높이 지도로 teacher를 학습하고 잡음 섞인 높이 지도로 student를 학습하는 구조와 같은 모양이다.

**Digital Twin** — 실제 PCD에서 만든 지형 에셋은 `assets/`에 두고 장면 설정(`SceneCfg`)에서 불러오는 형태가 된다.
태스크 로직과 에셋 경로를 분리해 두면, 지형을 바꿔도 MDP 코드는 건드리지 않는다.

## 4. 직접 해볼 것

1. entry point가 실제로 어떻게 적혀 있는지 확인한다.

   ```bash
   grep -n -A3 "entry-points" pyproject.toml
   ```

   `grep`(파일 안에서 글자 찾기), `-n`(줄 번호 표시), `-A3`(찾은 줄 뒤로 3줄 더 보여줌)

2. 태스크 ID가 등록되는 줄을 찾는다.

   ```bash
   grep -rn "gym.register" src/
   ```

   `-r`(하위 폴더까지 모두 찾기). 결과에서 `entry_point`, `env_cfg_entry_point`, `rsl_rl_cfg_entry_point` 세 키를 확인한다.

## 5. 오늘의 기초 다지기 — Python 패키지와 entry point

- **무엇인가:** 패키지는 "이름표가 붙은 코드 상자"다. `pyproject.toml`은 그 상자의 송장으로, 이름·버전·의존성과 함께 "이 상자 안에서 꺼내 쓸 수 있는 것" 목록(entry point)을 적는다.
- **왜 필요한가:** Isaac Lab 본체는 우리 프로젝트가 어디 있는지 모른다. `uv pip install -e .`(현재 폴더를 수정 가능한 상태로 설치)를 하면 송장이 파이썬 환경에 등록되고, Isaac Lab은 `isaaclab.tasks`라는 이름의 entry point를 모두 훑어서 우리 패키지를 찾는다.
- **오늘 페이지에서는:** 이 장치 덕분에 프로젝트에 `train.py`를 복사해 두지 않고도 `isaaclab train --task ...` 한 줄로 학습이 시작된다.

## 6. 셀프체크

**Q1.** 새 로봇(예: Vision60)에 같은 바이알 옮기기 태스크를 붙이려면 어느 폴더 옆에 무엇을 만드는가?

<details class="study-answer" markdown="1">
<summary>답 보기</summary>

`tasks/place_vial/config/so101/` 옆에 `config/vision60/`을 만든다. `mdp/`는 공유해서 그대로 쓴다.

</details>

**Q2.** `isaaclab train`이 프로젝트 안의 실행 스크립트 없이 동작하는 이유는?

<details class="study-answer" markdown="1">
<summary>답 보기</summary>

`pyproject.toml`의 `isaaclab.tasks` entry point로 패키지가 자동 import되고, 그때 `gym.register`가 태스크 ID와 환경·설정·학습 설정을 묶어 등록하기 때문이다.

</details>

**Q3.** 두 태스크 ID의 관측은 각각 무엇인가?

<details class="study-answer" markdown="1">
<summary>답 보기</summary>

`...-SO101`은 상태 관측(PPO 학습), `...-SO101-Camera`는 손목 카메라 64×48 RGB + 몸 감각(상태 정책에서 증류).

</details>

**Q4.** `SO101VialCameraEnvCfg`는 처음부터 새로 쓴 설정인가?

<details class="study-answer" markdown="1">
<summary>답 보기</summary>

아니다. 상태 태스크 설정 `SO101VialEnvCfg`를 상속하고 손목 카메라만 더한다. 그래서 두 태스크의 보상·리셋 규칙이 같다.

</details>

**Q5. (기초)** `uv pip install -e .`을 하지 않고 `isaaclab train --task IsaacTutorial-Place-Vial-SO101`을 실행하면 어떻게 될까?

<details class="study-answer" markdown="1">
<summary>답 보기</summary>

패키지가 파이썬 환경에 등록되지 않아 entry point를 찾을 수 없고, 태스크 ID도 등록되지 않아 "그런 환경 없음" 오류가 난다.

</details>
