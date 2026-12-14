---
layout: study-note
kind: doc
title: "1.1 Installation"
description: "rustup으로 stable Rust를 설치하고, linker가 왜 필요한지와 설치 확인·업데이트·삭제·오프라인 대비 방법을 정리한다."
category: RustBook
section: Ch 1. Getting Started
page_no: 1
importance: 1
date: 2026-12-11
source_url: https://doc.rust-lang.org/stable/book/ch01-01-installation.html
related: [C++ 비교, 로봇 PC]
thumbnail: assets/img/study/rust/thumbs/001-installation.svg
permalink: /study/rust/book/001-installation/
---

## Key ideas

이 노트는 장 소개(`ch01-00-getting-started`)도 함께 다룬다.

- **rustup**: Rust 버전과 관련 도구를 관리하는 명령줄 도구. 이걸로 최신 stable(안정판) 컴파일러를 설치한다. 인터넷이 필요하다.
- Linux/macOS 설치는 `curl … https://sh.rustup.rs -sSf | sh` 한 줄이다. 성공하면 `Rust is installed now. Great!`가 나온다.
- Rust는 컴파일 결과를 하나로 묶는 **linker**가 필요하다. linker 오류가 나면 C 컴파일러를 설치한다(Ubuntu는 `build-essential`). 일부 Rust 패키지가 C 코드에 의존하므로 C 컴파일러는 어차피 쓸모 있다.
- Windows는 rust-lang.org의 안내를 따르며, linker와 기본 라이브러리를 위해 Visual Studio를 설치하게 된다.
- 확인: `rustc --version` → `rustc x.y.z (abcabcabc yyyy-mm-dd)`(버전, 커밋 해시, 커밋 날짜). 안 나오면 `PATH`에 Rust가 들어 있는지 본다.
- 업데이트 `rustup update`, 삭제 `rustup self uninstall`, 오프라인 문서 `rustup doc`.
- 오프라인 대비: 뒤 예제에서 쓸 외부 crate(Rust 패키지)를 미리 받아 두면 `cargo … --offline`으로 쓸 수 있다.
- 책의 표기: `$`로 시작하면 터미널 명령이다(`$`는 치지 않는다). PowerShell 예시는 `>`로 시작한다.

<aside class="sn-note" markdown="1">
**컴파일과 링크** — 컴파일은 사람이 쓴 소스 코드를 CPU가 이해하는 기계어 조각으로 바꾸는 일이다. 링크는 그 조각들과 라이브러리(표준 C 라이브러리 등)를 묶어 **실행 파일 하나**로 만드는 일이고, 이것을 하는 프로그램이 linker(Linux에서는 보통 `cc`/`ld`)다. 그래서 rustc만 있고 linker가 없으면 마지막 단계에서 `linker 'cc' not found` 같은 오류가 난다.
</aside>

<figure>
  <div class="sn-fig"><img src="{{ '/assets/img/study/rust/001-installation/fig1.svg' | relative_url }}" alt="curl로 받은 스크립트가 rustup을 설치하고 rustup이 rustc와 cargo를 설치한다. 아래 줄: 소스 코드를 rustc가 컴파일하고 linker가 실행 파일로 묶는다"></div>
  <figcaption><strong>Figure 1.</strong> 위: 설치 흐름. 아래: rustc가 컴파일한 뒤 linker가 실행 파일을 만든다.</figcaption>
</figure>

## 명령과 역할

```bash
curl --proto '=https' --tlsv1.2 https://sh.rustup.rs -sSf | sh
sudo apt install build-essential
rustc --version
rustup update
rustup doc
```

| 명령 / 옵션 | 뜻 | 출력 |
| :--- | :--- | :--- |
| `curl` | 주소의 내용을 받아 화면(표준 출력)으로 내보냄 | 설치 스크립트 텍스트 |
| `--proto '=https'` | https만 허용 | — |
| `--tlsv1.2` | TLS 1.2 이상으로만 암호화 연결 | — |
| `-s` / `-S` / `-f` | 진행률 숨김 / 그래도 오류는 표시 / 서버 오류면 실패 처리 | — |
| 파이프 뒤의 `sh` | 받은 스크립트를 셸로 실행 | rustup 설치, `~/.cargo/bin`에 도구 |
| `sudo apt install build-essential` | gcc·make 등 C 빌드 도구 묶음 설치 | linker(`cc`) 사용 가능 |
| `rustc --version` | 컴파일러 버전 확인 | 예: `rustc 1.92.0 (ded5c06cf 2026-xx-xx)` (값은 예시) |
| `rustup doc` | 로컬 문서를 브라우저로 열기 | 브라우저 창 |

## 업무와의 연결

오늘은 설치뿐이라 로봇 업무와 직접 관련은 적다. 알아 둘 점만 적는다.

### C++과 비교
C++은 컴파일러(gcc/clang), 빌드(CMake), 패키지 관리(apt, vcpkg 등)가 따로다. Rust는 rustup(툴체인)과 cargo(빌드·패키지)로 통일되어 있어 팀원 환경을 맞추기 쉽다. ROS 2의 colcon + CMake 조합보다 단순하다.

### 로봇 PC
ROS 2 Humble이 설치된 Ubuntu 22.04에도 같은 방법으로 설치된다. rustup은 사용자 홈(`~/.cargo`, `~/.rustup`)에 설치되므로 시스템 ROS 설치를 건드리지 않는다(추론: 문서는 설치 위치를 명시하지 않으며, rustup의 기본 동작이다). 회사 망처럼 인터넷이 막힌 로봇 PC에서는 오프라인 대비 방법(의존성 미리 받기 + `--offline`)이 쓸모 있다.

## Try it

설치 후 PATH를 확인한다.

```bash
echo $PATH | tr ':' '\n' | grep cargo
```

<p class="sn-opt"><code>echo $PATH</code> PATH 값 출력 · <code>tr ':' '\n'</code> 콜론을 줄바꿈으로 바꿔 한 줄에 하나씩 · <code>grep cargo</code> cargo가 들어간 줄만. 예상 출력: <code>/home/daye/.cargo/bin</code>. 안 나오면 새 터미널을 열거나 <code>source ~/.cargo/env</code>.</p>

linker 오류를 체험하고 해결한다(컴파일 에러 읽기 연습).

```bash
echo 'fn main() { println!("hi") }' > hi.rs && rustc hi.rs && ./hi
```

<p class="sn-opt">성공하면 <code>hi</code>가 출력된다. <code>build-essential</code>이 없으면 <code>error: linker 'cc' not found</code>가 난다. 에러의 핵심 단어(<code>linker</code>, <code>cc</code>, <code>not found</code>)만 읽어도 "C 링커를 설치하라"는 뜻임을 알 수 있다.</p>

## Basics

<div class="sn-callout basics" markdown="1">
**`curl … | sh` 파이프**

**What:** 인터넷에서 받은 레시피(스크립트)를 읽지 않고 바로 요리사(`sh`)에게 넘기는 것.

**Why it matters:** 설치를 한 줄로 끝낼 수 있다. 대신 받은 내용을 그대로 실행하므로 **믿을 수 있는 주소(https, 공식 도메인)** 인지가 중요하다. `--proto '=https' --tlsv1.2`가 그 안전장치다.

**Here:** rustup 설치 스크립트를 https로만 받아 `sh`가 실행하고, 그 스크립트가 최신 stable Rust를 설치한다.
</div>

## Self-check

<details class="study-answer" markdown="1">
<summary>1. rustup은 무엇을 관리하는 도구인가?</summary>

Rust 버전과 관련 도구(rustc, cargo 등).

</details>

<details class="study-answer" markdown="1">
<summary>2. Ubuntu에서 linker 오류가 나면 무엇을 설치하나?</summary>

`build-essential`.

</details>

<details class="study-answer" markdown="1">
<summary>3. <code>rustc --version</code> 출력의 세 부분은?</summary>

버전 번호, 커밋 해시, 커밋 날짜.

</details>

<details class="study-answer" markdown="1">
<summary>4. Rust 업데이트와 삭제 명령은?</summary>

`rustup update`, `rustup self uninstall`.

</details>

<details class="study-answer" markdown="1">
<summary>5. 인터넷이 없는 PC에서 외부 crate를 쓰려면?</summary>

인터넷이 되는 곳에서 의존성을 미리 받아 두고 `cargo … --offline`으로 쓴다.

</details>

<details class="study-answer" markdown="1">
<summary>6. (기초) 컴파일과 링크의 차이는?</summary>

컴파일은 소스를 기계어 조각으로 바꾸는 것, 링크는 그 조각과 라이브러리를 실행 파일 하나로 묶는 것.

</details>

## Related

- [Rust Ch 3. cargo 명령어와 target/]({{ '/study/rust/chapter03-cargo-build/' | relative_url }}) — `cargo build`가 무엇을 어디에 만드는지
- [Rust Ch 1. Workspace, Package, Crate, Module]({{ '/study/rust/chapter01-workspace-package-crate/' | relative_url }})

## References

- [1.1 Installation](https://doc.rust-lang.org/stable/book/ch01-01-installation.html)
- [Chapter 1. Getting Started](https://doc.rust-lang.org/stable/book/ch01-00-getting-started.html)
