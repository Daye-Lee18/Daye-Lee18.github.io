---
layout: study-note
kind: doc
title: "Using turtlesim, ros2, and rqt"
description: "turtlesim과 teleop을 띄워 node·topic·service·action을 맛보고, rqt로 service를 호출하고, remapping으로 같은 프로그램이 다른 거북이를 조종하게 한다."
category: ROS2Tutorials
section: Beginner CLI Tools
page_no: 2
importance: 2
date: 2026-12-14
source_url: https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Introducing-Turtlesim/Introducing-Turtlesim.html
related: [Locomotion, SLAM, Digital Twin]
thumbnail: assets/img/study/ros2/thumbs/002-using-turtlesim-ros2-and-rqt.svg
permalink: /study/ros2/tutorials/002-using-turtlesim-ros2-and-rqt/
---

난이도 Beginner, 약 15분.

## Key ideas

- **turtlesim**(거북이가 움직이는 2D 학습용 시뮬레이터): ROS 2의 가장 기본 동작을 보여 주는 장난감 시뮬레이터. 실제 로봇이나 Gazebo, Isaac Sim에서 하게 될 일을 작게 미리 해 본다.
- **`ros2` 명령**(ROS 시스템을 관리하고 들여다보는 CLI 도구): node 실행, parameter 설정, topic 엿듣기 같은 일을 모두 이 명령의 하위 명령으로 한다. ROS 2 기본 설치에 들어 있다.
- **rqt**(ROS 2용 GUI 도구 모음): 명령줄로 할 일을 창에서 클릭으로 하게 해 준다. 오늘은 Service Caller plugin으로 service를 호출한다.
- **node, topic, service, action**은 오늘은 맛보기만 하고, 다음 튜토리얼(3~7번)에서 하나씩 자세히 다룬다.
  - node: 한 가지 일을 맡은 실행 단위
  - topic: 노드끼리 메시지를 흘려보내는 통로
  - service: 요청을 보내면 응답이 한 번 오는 통신
  - action: 오래 걸리는 일을 맡기고 진행 상황을 받는 통신
- **teleop**(사람이 키보드 등으로 원격 조종): 화살표 키를 한 번 누르면 거북이가 조금 움직이고 멈춘다. 문서는 이것을 안전 설계로 설명한다. 연결이 끊긴 뒤에도 로봇이 마지막 명령을 계속 수행하면 위험하기 때문이다.
- **같은 이름 충돌**: 이미 있는 이름(`turtle1`)으로 spawn하면 `A turtle named [turtle1] already exists` 에러가 난다.
- **remapping**(실행할 때 topic·action 이름을 바꿔 끼우기): 코드를 고치지 않고 `--ros-args --remap 원래이름:=새이름`으로 같은 프로그램이 다른 대상을 조종하게 한다.

<aside class="sn-note" markdown="1">
**remapping이 왜 중요한가** — `turtle_teleop_key`는 코드 안에 `turtle1/cmd_vel`로 보내도록 적혀 있어서, 같은 프로그램을 하나 더 띄워도 turtle1만 움직인다. remap은 프로그램이 `turtle1/cmd_vel`에 보내려 할 때 실제로는 `turtle2/cmd_vel`에 보내도록 이름표만 바꾼다. 실무에서는 예를 들어 드라이버가 `/points`로 내보내는 점군을 SLAM 노드가 기대하는 `/velodyne_points`로 이어 붙일 때 쓴다.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/ros2/002-using-turtlesim-ros2-and-rqt/fig1.svg' | relative_url }}" alt="teleop 노드가 /turtle1/cmd_vel topic과 rotate_absolute action으로 turtlesim 노드를 조종하고, rqt가 /spawn과 /turtle1/set_pen service를 호출한다"></div>
  <figcaption><strong>Figure 1.</strong> 오늘 띄우는 것들. 두 process가 topic·action으로 이어지고, rqt(또는 <code>ros2 service call</code>)가 service를 부른다.</figcaption>
</figure>

## 명령과 인터페이스

### 1. `ros2 pkg executables turtlesim`
패키지 안의 실행 파일 목록을 보여 준다. 입력은 패키지 이름 `turtlesim`.

```text
turtlesim draw_square
turtlesim mimic
turtlesim turtle_teleop_key
turtlesim turtlesim_node
```

### 2. `ros2 run turtlesim turtlesim_node`
패키지 안의 실행 파일 하나를 process로 띄운다.

```text
[INFO] [turtlesim]: Starting turtlesim with node name /turtlesim
[INFO] [turtlesim]: Spawning turtle [turtle1] at x=[5.544445], y=[5.544445], theta=[0.000000]
```

- 해석: `turtle1`의 초기 자세는 위치 (5.544, 5.544) m, 방향 0 rad(화면 오른쪽을 향함).
- 기준 프레임: 문서에 명시 없음. turtlesim은 tf2 프레임을 내보내지 않는다. 추론하면 창 왼쪽 아래가 원점, x는 오른쪽, y는 위쪽이고 창 크기는 약 11.09 m × 11.09 m. tf2 형식으로 쓰면 `turtle1 위치 [frame_id=world(창 왼쪽 아래) → child=turtle1] = (5.544, 5.544) m, yaw=0.0 rad`.
- 확인 방법: 다음 회차에서 `ros2 topic echo /turtle1/pose`로 값을 직접 본다.

### 3. `ros2 run turtlesim turtle_teleop_key`
키 입력을 속도 명령으로 바꿔 `/turtle1/cmd_vel`로 보낸다. 메시지 타입은 `geometry_msgs/msg/Twist`.

```text
# ↑ 키 한 번
Twist{ linear:  {x: 2.0, y: 0.0, z: 0.0},   # m/s
       angular: {x: 0.0, y: 0.0, z: 0.0} }  # rad/s
```

- 해석: 거북이 몸 앞쪽으로 2.0 m/s의 속도를 짧게 내라는 뜻. ← 키는 `angular.z = 2.0`(반시계 방향 2.0 rad/s 회전).
- 숫자 출처: 문서에는 숫자가 없다. 2.0은 turtlesim 소스 코드의 기본 배율에서 추론한 값이니 `ros2 topic echo /turtle1/cmd_vel`로 확인할 것.
- 기준 프레임: 문서에 명시 없음. 추론하면 선속도는 [frame_id=turtle1(거북이 몸) → child=turtle1] 기준이고, x가 거북이 앞, z가 화면 밖이다. 로봇의 `cmd_vel`이 보통 `base_link` 기준인 것과 같은 관례(REP-103: x 앞, y 왼쪽, z 위).

### 4. `ros2 node list` / `ros2 topic list` / `ros2 service list` / `ros2 action list`
지금 떠 있는 node, topic, service, action 이름을 나열한다. turtlesim과 teleop이 실행 중일 때 `ros2 node list`:

```text
/turtlesim
/teleop_turtle
```

### 5. `/spawn` service
| 항목 | 내용 |
| :--- | :--- |
| 타입 | `turtlesim/srv/Spawn` |
| 요청(입력) | `{x: 1.0, y: 1.0, theta: 0.0, name: 'turtle2'}` — x, y는 float32 [m], theta는 float32 [rad] |
| 기준 프레임 | 문서에 명시 없음. 추론하면 [frame_id=world(창 왼쪽 아래) → child=turtle2] |
| 응답(출력) | `{name: 'turtle2'}` |
| 결과 | 창 왼쪽 아래 근처에 새 거북이가 생기고, 목록에 `/turtle2/...` 항목이 생긴다 |

### 6. `/turtle1/set_pen` service
| 항목 | 내용 |
| :--- | :--- |
| 타입 | `turtlesim/srv/SetPen` |
| 요청 예시 | `{r: 255, g: 0, b: 0, width: 5, off: 0}` — r, g, b는 0~255 정수 색상값, width는 선 두께(픽셀), off가 1이면 펜을 들어 선을 그리지 않음 |
| 응답 | 빈 값 |
| 결과 | turtle1이 두께 5의 빨간 선을 그린다 |

### 7. `/turtle1/rotate_absolute` action
- 타입: `turtlesim/action/RotateAbsolute`
- 목표(goal) 예시: `{theta: 1.57}` [rad] — 화면 위쪽(+y)을 향하도록 돌라는 절대 각도. 기준은 추론하면 [frame_id=world → child=turtle1]의 yaw.
- teleop에서는 G/B/V/C/D/E/R/T 키가 이 action을 보낸다.

### 8. remap 실행

```bash
ros2 run turtlesim turtle_teleop_key --ros-args --remap turtle1/cmd_vel:=turtle2/cmd_vel --remap turtle1/rotate_absolute:=turtle2/rotate_absolute
```

<p class="sn-opt"><code>--ros-args</code> 여기부터는 ROS 전용 인자라는 표시 · <code>--remap A:=B</code> 이름 A를 B로 바꿔 연결</p>

### 9. `rqt` / `rqt --force-discover`
`rqt`는 GUI 도구를 연다. `--force-discover`는 plugin 목록을 강제로 다시 찾는다. Plugins 메뉴가 비어 있을 때 쓴다.

### 10. 종료
`turtlesim_node` 터미널은 `Ctrl + C`(실행 중인 process에 중단 신호 보내기), teleop 터미널은 `q`.

## 업무와의 연결

### 사족보행 (sim-to-real)
teleop이 짧게 움직이고 멈추는 설계는 실기 배포의 command timeout(일정 시간 명령이 없으면 속도를 0으로 바꾸는 안전 장치)과 같은 개념이다. Isaac Lab velocity tracking 정책이 받는 `(vx, vy, ωz)` 명령은 실기에서 보통 `/cmd_vel`(Twist, `base_link` 기준)로 들어오므로, Twist의 `linear.x`, `linear.y`, `angular.z`를 정책의 command 관측 3차원에 대응시킨다.

### SLAM
rosbag 재생 때 실제 센서 topic 이름과 SLAM 패키지가 기대하는 이름이 다르면 `--remap`으로 맞춘다. turtlesim에는 tf2가 없어 위치의 기준 프레임을 문서에서 확인할 수 없었다. 실제 SLAM에서 `map → odom → base_link`를 tf2로 명시해야 하는 이유와 같다.

### Digital Twin
turtlesim은 "시뮬레이터 node + 제어 node를 topic으로 연결"하는 가장 작은 구조다. 실제 자율주행 스택을 시뮬레이터에 붙일 때도 시뮬레이터가 센서 topic을 내보내고 스택이 `/cmd_vel`이나 제어 topic으로 답한다. 이름이 안 맞으면 remap으로 해결한다.

## Try it

Ubuntu 22.04 + ROS 2 Humble 기준.

**실습 1. 설치와 실행**

```bash
source /opt/ros/humble/setup.bash
sudo apt update
sudo apt install ros-humble-turtlesim ros-humble-rqt ros-humble-rqt-common-plugins
ros2 run turtlesim turtlesim_node
```

<p class="sn-opt"><code>source</code> 파일 안의 설정(환경 변수)을 지금 터미널에 적용 · <code>sudo</code> 관리자 권한으로 실행 · <code>apt update</code> 설치 가능한 패키지 목록을 새로 받음 · <code>apt install</code> 패키지 설치. 예상 출력은 위 2번의 <code>[INFO] ... Spawning turtle [turtle1] at x=[5.544445] ...</code>.</p>

**실습 2. 같은 일을 CLI로** (다음 회차 예습. 새 터미널에서 source 먼저)

```bash
ros2 service call /spawn turtlesim/srv/Spawn "{x: 1.0, y: 1.0, theta: 0.0, name: 'turtle2'}"
ros2 topic list | grep turtle2
```

<p class="sn-opt"><code>ros2 service call &lt;이름&gt; &lt;타입&gt; "&lt;요청&gt;"</code> service를 한 번 호출 · <code>|</code> 앞 명령의 출력을 뒤 명령에 넘김 · <code>grep turtle2</code> turtle2가 들어간 줄만 남김</p>

```text
response: turtlesim.srv.Spawn_Response(name='turtle2')
/turtle2/cmd_vel
/turtle2/color_sensor
/turtle2/pose
```

그다음 위 8번의 remap 명령으로 teleop을 하나 더 띄워 turtle2가 움직이는지 확인한다.

## Basics

<div class="sn-callout basics" markdown="1">
**process와 프로세스 간 통신**

**What:** process는 메모리 공간을 따로 받은 실행 중인 프로그램이다. 각자 방이 따로 있는 사람과 같다.

**Why it matters:** process끼리는 서로의 메모리를 직접 볼 수 없어서 데이터를 주고받을 통로가 필요하다. ROS 2에서는 DDS(노드 사이 메시지 배달을 맡는 통신 미들웨어)가 이 통로를 맡는다.

**Here:** `ros2 run`을 할 때마다 process가 하나씩 생긴다. `turtlesim_node`와 `turtle_teleop_key`는 서로 다른 process인데도 `/turtle1/cmd_vel` topic으로 속도 명령을 주고받는다. 그래서 터미널을 따로 열어 실행해도 조종이 된다. 52번(intra-process communication)에서는 같은 process 안에서 복사 없이 주고받는 방법을 배운다.
</div>

<div class="sn-callout basics" markdown="1">
**`apt`와 `sudo`**

**What:** `apt`는 Ubuntu의 앱스토어 같은 패키지 관리자, `sudo`는 "관리자 열쇠로 한 번 실행"하는 명령이다.

**Why it matters:** `apt`는 시스템 전체 폴더(`/opt/ros/humble`)에 설치하므로 관리자 권한이 필요하다.

**Here:** `ros-humble-turtlesim`처럼 `ros-<배포판>-<패키지>` 이름으로 ROS 패키지를 설치한다. Isaac Lab에서 쓰던 `uv`/`pip`은 Python 가상환경 안에만 설치하고 sudo가 필요 없다는 점이 다르다.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. 거북이를 하나 더 spawn한 뒤 teleop을 그대로 하나 더 띄우면 왜 turtle1만 움직일까? 해결 방법은?</summary>

teleop 코드가 `turtle1/cmd_vel`로 보내도록 적혀 있기 때문이다. `--ros-args --remap turtle1/cmd_vel:=turtle2/cmd_vel --remap turtle1/rotate_absolute:=turtle2/rotate_absolute`로 실행한다.

</details>

<details class="study-answer" markdown="1">
<summary>2. <code>/spawn</code> service의 요청 필드 4개와 각 단위는?</summary>

x [m], y [m], theta [rad], name(문자열). 응답은 생성된 이름.

</details>

<details class="study-answer" markdown="1">
<summary>3. teleop에서 화살표 키를 한 번 누르면 거북이가 멈추는 이유를 문서는 어떻게 설명하나?</summary>

운영자와 연결이 끊겼을 때 로봇이 마지막 명령을 계속 수행하면 안 되기 때문(안전).

</details>

<details class="study-answer" markdown="1">
<summary>4. rqt의 Plugins 메뉴에 Services가 보이지 않으면 어떻게 하나?</summary>

rqt를 닫고 `rqt --force-discover`로 다시 연다.

</details>

<details class="study-answer" markdown="1">
<summary>5. (기초) 두 노드가 서로 다른 process인데 어떻게 속도 명령을 주고받을 수 있나?</summary>

메모리는 공유하지 않고, DDS가 topic 메시지를 process 사이로 배달한다.

</details>

<details class="study-answer" markdown="1">
<summary>6. (기초) <code>sudo apt install ros-humble-turtlesim</code>과 <code>pip install</code>의 차이는?</summary>

apt는 Ubuntu 시스템 전체(`/opt/ros/humble`)에 관리자 권한으로 설치하고, pip은 Python 패키지를 (주로 가상환경 안에) 설치한다.

</details>

<details class="study-answer" markdown="1">
<summary>7. <code>/turtle1/set_pen</code>에 <code>{r: 255, g: 0, b: 0, width: 5, off: 0}</code>를 보내면 어떤 일이 생기나?</summary>

turtle1이 이후 움직일 때 두께 5의 빨간 선을 그린다.

</details>

## Related

- [ROS 2 Ch 1. ros2 run과 ros2 launch]({{ '/study/ros2/chapter01-run-and-launch/' | relative_url }}) — `ros2 run`의 두 인자가 어디서 오는지
- [Edge Computing Ch 6. ROS 2 as a Robotics Middleware]({{ '/study/edge_computing/chapter06-ros2/' | relative_url }}) — node, topic, service, action, DDS

## References

- [Using turtlesim, ros2, and rqt (Humble)](https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Introducing-Turtlesim/Introducing-Turtlesim.html)
