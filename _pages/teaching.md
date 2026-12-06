---
layout: page
permalink: /teaching/
title: Teaching
description: classes, workshops, and teaching material
nav: true
nav_order: 6
teaching:
  - university: Seoul National University
    courses:
      - title: C++ Project-Based Programming
        role: Self-Study Material
        term: 2026
        badge: C++/Project
        points:
          - label: 내용
            text: C++ 기초 문법을 작은 프로젝트 단위로 학습하는 Jupyter Book 자료
          - label: 구성
            text: Calculator, Number Game, Grade Manager, Contact Class, Bank Account, STL/File I/O, Final Project
          - label: 링크
            text: '<a href="https://daye-lee18.github.io/cpp-project-book/" target="_blank" rel="noopener">Course page</a>'

      - title: Python for Algorithmic Problem Solving
        role: Instructor
        term: 2025-09-01 ~ Now (Tue/Thur 14:00–17:00)
        badge: 파이썬기초/알고리즘
        points:
          - label: 강의 목표
            text: Python 기초 → 코딩 테스트 알고리즘(DFS/BFS, Backtracking, DP 등)까지 단계적 학습.
          - label: 실습 중심
            text: 주차별 개념 설명 + 모의 코테 리뷰 세션 운영.
          - label: 언어
            text: 영어로 진행 및 쉬운 한국어 병행
          - label: 링크
            text: '<a href="https://daye-lee18.github.io/mybook/intro.html" target="_blank" rel="noopener">Course page</a>'

      - title: Introduction to Computing
        role: Tutor & Substitute Teaching Assistant
        term: 2025 Spring, 2025 Summer
        badge: Tutoring/대체조교
        points:
          - label: 담당
            text: 주간 튜터링(질의응답·디버깅 가이드) + 결원 시 대체 조교로 강의/실습 진행.
          - label: 내용
            text: 파이썬 기초, 자료형/제어문/함수, 파일 I/O, 기초 자료구조 실습과 과제 피드백.
          - label: 운영
            text: 일대다 튜터-튜티 매칭 및 이메일/카톡 메신저 이용 질의응답
          - label: 링크
            text: '<a href="https://haesunbyun.github.io/Basic-Computing-Ver.2/intro.html" target="_blank" rel="noopener">Course page</a>'

  - university: Private Class
    courses:
      - title: Supply Chain Data Analysis with Kaggle
        role: Instructor
        term: 2026
        badge: Python/데이터분석
        points:
          - label: 내용
            text: Kaggle 공개 공급망 데이터로 pandas·matplotlib·seaborn 데이터 분석을 미션 단위로 실습
          - label: 구성
            text: 치트시트, Mission 0–7 (데이터 받기 → 정제 → 운송비·공급사·재고 분석 → 보고), Windows/WSL·Claude Code·Orca 개발 도구 가이드
          - label: 환경
            text: Windows · WSL(Ubuntu) · VSCode · GitHub
          - label: 링크
            text: '<a href="https://daye-lee18.github.io/kaggle-scm-lesson/" target="_blank" rel="noopener">Course page</a>'

      - title: IB DP Tutoring (Mathematics & Computer Science)
        role: Private Tutor
        term: 2025 ~ 2026
        badge: IB DP HL
        points:
          - label: 과목 및 범위
            text: '<strong>Mathematics HL:</strong> Pure Mathematics (P3/P4) + IB DP AA HL (5 Topics) | <strong>Computer Science HL:</strong> All 8 Topics (153+ problems analyzed)'
          - label: 자료 규모
            text: 13개 Topics, 250+ 실제 시험 문제, 90,000+ 단어 교재. Foundation → Intermediate → Advanced 단계별 학습
          - label: 특징
            text: Past papers 기반 step-by-step 풀이, 최근 시험 트렌드 분석, 시험 전략 및 팁 포함
          - label: 언어
            text: 영어 한국어 병행
          - label: 링크
            text: '<a href="https://daye-lee18.github.io/math_tutoring/" target="_blank" rel="noopener">Course page (Math & CS)</a>'

      - title: COTE prep
        role: Self-Study Material
        term: 2026
        badge: SW 역량 테스트
        points:
          - label: 내용
            text: SW역량테스트 핵심 패턴 (시뮬레이션, BFS/DFS, 완전탐색) 및 실전 전략 정리
          - label: 링크
            text: '<a href="https://daye-lee18.github.io/samsung_cote_prep/intro.html" target="_blank" rel="noopener">Study Guide</a>'
---

{% include teaching_cards.liquid %}
