# Native 공개 통합 검증 기록

2026-12-16, 공개 기준 `ca98212fe37ae8a982c5daa123190619b8974837`에서 선별 통합했다. 원 개발 snapshot은 `52e3d2017029ab86056aea4cd655c38404d2a754`, 설치본의 git 기준은 `492278f593f040a9c18c4e2acf42861127c73582`(1.1.0)였다. 개발본과 설치본은 읽기 전용으로 대조했다. 원 개발 git 부모를 병합하지 않았고 기존 공개 모델 자산·태그·릴리스는 변경하지 않았다.

## 실제 확인

| 환경 | 확인 수준 |
| --- | --- |
| Windows x64 로컬 | 빈 사용자·앱·Turnbook 프로필과 실패하는 native Python sentinel만 있는 PATH에서 전체 설치·서비스 시작/중복 잠금/감독 재시작·MCP 자동 시작·OpenCode 캡처·마스킹·Python 참조와 fingerprint 일치·hook·recall/context/remember/forget/checkpoint/folder/code_activity·암호화 공유의 두 번째 프로필 수신·viewer·제거 통과. 공개 round3 실제 native 로딩·추론·on/off 통과. 제품 실행 중 Python 자식·sentinel 호출 0건. |
| Windows/macOS/Linux Actions | native front/core 빌드, Rust 테스트, Python 서비스와 front/hook 비교, FTS·rerank 비교, 공개 round3 다운로드·해시·Rust/Python 실추론 비교 통과. 세 OS 전체 GUI 앱 상호작용·native 설치 수명주기를 모두 확인했다는 뜻은 아님. |
| Python 로컬 | 연구 149 passed / 2 skipped, 사서·hook·공개 manifest 수정 회귀 32 passed, Ruff 통과. 전체 행렬의 최종 결과는 아래 CI 링크에서 확인한다. |

초기 [native CI](https://github.com/goyohan0611-png/turnbook/actions/runs/49720688684)는 세 OS 모두 성공했다. OS마다 front Rust 테스트 1개, front/hook/service Python 비교 19개, core Rust 테스트 Windows 8개·macOS/Linux 7개를 실행했다. 실제 모델 점수는 각 OS 안에서 Rust/Python 최대 차이 0.0이었다. CPU kernel 차이로 서로 다른 OS의 부동소수점 값이 같다고 주장하지 않는다.

`research/turnbook_query_rewrite/demo_librarian.py`를 공개 두 모델과 합성 SQLite 4행으로 실행했다. keyword 후보는 index/proof/decoy, hybrid는 index/proof/decoy/ko, 현재 교환 단위 사서는 proof/index/ko/decoy, 모델 누락은 hybrid와 동일했다. 출처와 영어 근거가 보존됐다. 로컬 한 번의 네 검색 대조 전체는 31.34초였고, 모델 준비·초기화가 섞인 이 수치를 요청별 latency나 최종 답변 정확도로 해석하지 않는다. 기존 README 그래프·대표 녹화는 과거 측정으로 보존했다.

## 발견과 수정

- 미존재 개발용 모델 release URL과 공개되지 않은 export 파일의 설치 의존성을 실제 공개 round3 두 파일 manifest로 교체했다.
- 최신 Tokenizers 1.x는 기존 padding/encoding API를 변경한다. Python 호환판은 검증한 `>=0.15,<1` 범위를 명시했다. Rust crate는 lockfile의 별도 0.21 계열이다.
- Python 사서의 polling 횟수 기반 기한은 scheduler 지연 때 늦은 점수를 수락할 수 있었다. monotonic deadline과 완료 event로 실제 경과 시간을 검사한다.
- OS 모의 테스트가 POSIX에서 WindowsPath를 생성한 문제와 비공개 export 경로·누락 연구 모듈 참조를 공개/합성 입력으로 보완했다.
- 연구 harness의 고정된 로컬 자격정보 파일 조회는 제거하고, 승인된 유료 실행에서도 명시적인 `OPENAI_API_KEY`만 받게 했다. 실제 자격정보 값은 포함하지 않았다. 이번 검증은 유료 API 호출이나 새 학습을 수행하지 않았다.
- 두 연구 skip은 별도 LongMemEval 원본과 과거 benchmark subset이 필요한 검사다. 합성 protocol·누출 방지·분할·복구 테스트는 실행했다.
- macOS의 `/var`와 `/private/var`, Windows의 긴 경로와 8.3 경로는 같은 PostgreSQL 프로그램으로 판정하도록 실제 경로를 비교한다. 문자열만 비교하면 열린 다른 클라이언트를 끊는 불필요한 재시작이 생겼다.
- Windows CI의 initdb는 권한을 낮춰 실행한다. 사용자 전용 ACL을 가진 mkdtemp 앱 프로필에서 runtime DLL을 읽지 못하므로 합성 테스트 프로필만 임시 부모 폴더의 권한을 상속하게 했다. 제품 프로필 권한을 완화한 변경은 아니다.
- 반복 검증 중 PostgreSQL 다운로드 mirror가 HTTP 429를 반환했다. 제한된 재시도·Retry-After 처리, CI의 runtime cache와 동시 실행 상한으로 같은 고정 파일의 반복 다운로드를 줄였다. 해시 검사는 유지한다.
- native hook은 인증과 응답 전체에 실제 경과 시간 상한을 적용한다. Windows 소켓 timeout의 지연으로 3초 설정이 약 4.09초에 끝난 CI 사례를 수정했고, 원래 4초 이내 검사는 완화하지 않았다. 로컬 front/service 비교 19개와 core 테스트 8개, 수정 후 Python 없는 전체 인수를 다시 통과했다.
- 배포 바이너리와 향후 플랫폼 wheel에는 Cargo 의존성의 실제 license/notice 텍스트를 함께 묶는다. registry archive에 root license가 빠진 RustPython·UNIC은 `.cargo_vcs_info`의 commit과 일치하는 공개 upstream 고지를 포함했다. 로컬 GNU target의 bundled feature 해석에서 173개 의존성 버전의 고지를 수집했고, 생성 index에는 머신 경로를 기록하지 않는다. wheel에 binary·manifest·SQL·의존성 고지가 포함되는지도 별도 빌드로 확인했다.

## 제한과 공개 검토

Round4b의 INT8 손실과 AI Hub 공개 조건, final128의 미완료 학습·검증은 [모델 판단](native-release.md#배포-모델-판단)에 명시했다. 개인 원문·DB·프로필·로그·IP 연결정보·중간 가중치·실제 로컬 경로·실험 자격정보를 최종 배포 tree에 포함하지 않는다. 초기 staged 검사 324파일 약 3.9MB에서 대형 바이너리와 자격정보 값은 없었고 demo 파일 변경은 0건이었다. 최종 main 반영 전 전체 diff와 새 자산을 다시 검사한다.

[최종 공개 검토 PR #4](https://github.com/goyohan0611-png/turnbook/pull/4) · [native Actions](https://github.com/goyohan0611-png/turnbook/actions/workflows/native.yml) · [Python Actions](https://github.com/goyohan0611-png/turnbook/actions/workflows/tests.yml)
