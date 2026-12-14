---
layout: study-note
kind: doc
title: "Configuring environment"
description: "setup.bash를 source해 underlay 위에 overlay를 쌓고, ROS_DOMAIN_ID와 ROS_LOCALHOST_ONLY로 통신 범위를 정한다."
category: ROS2Tutorials
section: Beginner CLI Tools
page_no: 1
importance: 1
date: 2026-12-10
source_url: https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Configuring-ROS2-Environment.html
related: [Locomotion, Digital Twin]
thumbnail: assets/img/study/ros2/thumbs/001-configuring-environment.svg
permalink: /study/ros2/tutorials/001-configuring-environment/
---

## Key ideas

- ROS 2는 **셸 환경 변수**로 여러 workspace(내가 ROS 2 패키지를 개발하는 폴더)를 합친다.
- 핵심 설치본 `/opt/ros/humble`이 **underlay**(바닥층)이고, 그 위에 source한 내 workspace가 **overlay**(위층)다. 어떤 workspace든 그 뒤에 source하는 workspace의 underlay가 될 수 있다.
- 새 터미널을 열 때마다 setup 파일을 source해야 `ros2` 명령과 패키지가 보인다. 매번 하기 싫으면 `~/.bashrc`(셸이 시작할 때 읽는 파일)에 넣는다.
- 확인: `printenv | grep -i ROS`에 `ROS_VERSION=2`, `ROS_PYTHON_VERSION=3`, `ROS_DISTRO=humble`이 보여야 한다.
- `ROS_DOMAIN_ID`: 같은 네트워크에서 노드 그룹을 나누는 정수. 그룹마다 고유한 값을 고른다.
- `ROS_LOCALHOST_ONLY=1`: 통신을 이 컴퓨터 안으로만 제한한다. 기본은 제한 없음. 교실처럼 여러 로봇이 같은 topic 이름을 쓰면 서로 섞이므로 그때 쓴다.

<aside class="sn-note" markdown="1">
**source란?** — `source 파일`은 그 파일 안의 명령을 **지금 이 셸에서** 실행한다. 그래서 파일이 설정한 환경 변수(`PATH`, `AMENT_PREFIX_PATH` 등)가 현재 터미널에 남는다. `bash 파일`로 실행하면 새 셸에서 돌고 끝나서 현재 터미널에는 아무것도 남지 않는다. 터미널마다 환경이 따로이므로 새 터미널은 다시 source해야 한다.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/ros2/001-configuring-environment/fig1.svg' | relative_url }}" alt="underlay /opt/ros/humble 위에 overlay workspace를 source하고, 현재 셸에서 ROS_DOMAIN_ID와 ROS_LOCALHOST_ONLY를 export한다"></div>
  <figcaption><strong>Figure 1.</strong> 셸 하나의 환경이 쌓이는 순서. 아래층부터 source하고, 통신 범위는 환경 변수로 정한다.</figcaption>
</figure>

## 명령과 역할

```bash
source /opt/ros/humble/setup.bash
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
printenv | grep -i ROS
export ROS_DOMAIN_ID=7
export ROS_LOCALHOST_ONLY=1
```

| 명령 | 입력 | 출력 / 효과 |
| :--- | :--- | :--- |
| `source /opt/ros/humble/setup.bash` | setup 파일 | 현재 셸에 ROS 2 환경 변수 설정 |
| `echo "…" >> ~/.bashrc` | 문자열 | `>>`(파일 끝에 덧붙이기). 새 터미널마다 자동으로 source |
| `printenv` | 없음 | 모든 환경 변수 출력 |
| `grep -i ROS` | 앞 명령의 출력 | `-i`(대소문자 무시)로 ROS가 들어간 줄만 |
| `export ROS_DOMAIN_ID=7` | 정수 | 이 셸에서 뜬 노드는 domain 7 안에서만 서로 보임 |
| `export ROS_LOCALHOST_ONLY=1` | 1 | 이 셸의 노드는 다른 컴퓨터와 통신하지 않음 |

`printenv | grep -i ROS`의 예상 출력:

```text
ROS_VERSION=2
ROS_PYTHON_VERSION=3
ROS_DISTRO=humble
ROS_LOCALHOST_ONLY=0
```

<p class="sn-opt">마지막 줄은 설정 상태에 따라 다르거나 없을 수 있다(추론).</p>

## 업무와의 연결

### 사족보행 실기 배포
Vision60과 조종 PC가 광링크로 같은 네트워크에 있을 때, 두 컴퓨터의 `ROS_DOMAIN_ID`가 같아야 topic이 보인다. 반대로 옆 팀 로봇과 섞이지 않으려면 다른 ID를 쓴다. DDS discovery와 여러 PC 설정은 저녁 스터디 15·16번에서 더 깊게 다룬다.

### Digital Twin
시뮬레이터(Isaac Sim ROS 2 bridge)와 실제 자율주행 스택을 한 PC에서 돌리면서 실차 네트워크로 메시지가 새면 안 될 때 `ROS_LOCALHOST_ONLY=1`이 안전장치가 된다.

### overlay
회사 패키지 workspace를 `/opt/ros/humble` 위에 overlay로 source한다. 같은 이름의 패키지가 있으면 overlay 쪽이 우선한다(추론: 나중에 source한 경로가 앞에 붙기 때문).

## Try it

두 터미널에서 domain 분리를 확인한다.

```bash
# 터미널 A
export ROS_DOMAIN_ID=1 && ros2 run demo_nodes_cpp talker
# 터미널 B
export ROS_DOMAIN_ID=2 && ros2 run demo_nodes_cpp listener
```

<p class="sn-opt"><code>&amp;&amp;</code> 앞 명령이 성공하면 뒤 명령 실행. B는 아무것도 받지 못한다. B를 <code>ROS_DOMAIN_ID=1</code>로 바꾸면 <code>I heard: [Hello World: 5]</code>처럼 받기 시작한다.</p>

`.bashrc`에 제대로 들어갔는지 확인한다.

```bash
tail -n 3 ~/.bashrc
```

<p class="sn-opt"><code>tail -n 3</code> 파일 끝 3줄. <code>source /opt/ros/humble/setup.bash</code>가 보여야 한다. 같은 줄이 여러 번 있으면 지운다.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**환경 변수**

**What:** "터미널에 붙어 있는 메모지". 프로그램은 실행될 때 이 메모지를 읽고 동작을 바꾼다.

**Why it matters:** 같은 `ros2` 프로그램이라도 어떤 배포판(humble), 어떤 domain(7), 어디까지 통신할지(localhost)를 코드 수정 없이 바꿀 수 있다.

**Here:** setup.bash가 `ROS_DISTRO`, `PATH` 같은 메모지를 붙이고, 우리가 `ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`를 더 붙인다. `export`가 없으면 그 셸에서 실행한 프로그램(자식 프로세스)에게 전달되지 않는다.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. underlay와 overlay의 차이는?</summary>

underlay는 바닥(핵심 설치본), overlay는 그 위에 source한 workspace.

</details>

<details class="study-answer" markdown="1">
<summary>2. 새 터미널에서 <code>ros2</code>가 "command not found"라면 무엇을 먼저 의심하나?</summary>

setup.bash를 source했는지.

</details>

<details class="study-answer" markdown="1">
<summary>3. <code>printenv | grep -i ROS</code>에서 <code>|</code>와 <code>-i</code>는 각각 무엇을 하나?</summary>

`|`는 앞 명령의 출력을 뒤 명령으로 넘기고, `-i`는 대소문자를 무시한다.

</details>

<details class="study-answer" markdown="1">
<summary>4. 로봇 PC와 조종 PC 사이에서 topic이 안 보일 때 확인할 환경 변수 두 개는?</summary>

`ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`.

</details>

<details class="study-answer" markdown="1">
<summary>5. <code>ROS_LOCALHOST_ONLY=1</code>은 언제 쓰나?</summary>

다른 컴퓨터와의 통신을 막고 이 컴퓨터 안에서만 쓰고 싶을 때(교실, 여러 로봇이 있는 환경 등).

</details>

<details class="study-answer" markdown="1">
<summary>6. (기초) <code>export</code> 없이 <code>ROS_DOMAIN_ID=7</code>만 쓰면 무엇이 달라지나?</summary>

셸 변수로만 남아 `ros2` 같은 자식 프로그램에 전달되지 않는다.

</details>

## Related

- [Edge Computing Ch 8. Networking for Robots]({{ '/study/edge_computing/chapter08-robot-networking/' | relative_url }}) — 여러 PC 사이의 `ROS_DOMAIN_ID`, DDS discovery 문제 해결
- [Edge Computing Ch 6.2. ROS 2 파일 시스템과 빌드 시스템]({{ '/study/edge_computing/chapter06a-ros2-build-system/' | relative_url }}) — underlay/overlay, colcon
- [Edge Computing Ch 9.5. Docker 실전]({{ '/study/edge_computing/chapter09b-docker-workspace-workflow/' | relative_url }}) — 컨테이너 안의 ROS 2 환경 변수

## References

- [Configuring environment (Humble)](https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Configuring-ROS2-Environment.html)
- [원본 .rst](https://raw.githubusercontent.com/ros2/ros2_documentation/humble/source/Tutorials/Beginner-CLI-Tools/Configuring-ROS2-Environment.rst)
