# Rust 네이티브 공개 통합

공개 main의 Python 호환판 위에 마지막 제품 개발 소스를 선별하여 추가했다. 개발용 git 이력은 병합하지 않았다. 기존 한국어 포트폴리오 README, 그래프 5개와 대표 녹화는 유지한다.

## 실행 경계

Rust는 MCP front, 메시지 hook, 서비스 시작·감독·재시작, SQLite 스키마·마이그레이션, 캡처 reader·개인정보 마스킹·파일/코드 watcher, FTS·의미 검색·발췌, 메모리 쓰기·삭제, 교환 단위 인덱스, 사서, 암호화 폴더·PostgreSQL 공유, 프로젝트 ledger·hub, 설치·자동 시작·viewer를 담당한다. 모델 실행은 CPU ONNX Runtime을 동적으로 로드한다. 모델과 ORT는 첫 준비 때 네트워크가 필요하다.

Python 구현과 기존 console 명령은 호환 경로로 유지한다. native 프로그램이 없거나 `core`를 선택하지 않은 pip 환경은 Python을 사용한다. PyTorch 학습·ONNX 변환·연구 평가도 Python이다. `scripts/install.ps1`과 `install.sh`는 기존 uv/Python 설치 경로이며, 이 경로를 Python 없는 native 설치라고 부르지 않는다. 현재 native installer의 인수는 `turnbook-install --help`로 확인한다.

## 소스에서 native 설치

Rust stable, C compiler, OS의 curl·tar·unzip이 필요하다. SQLite와 zlib를 포함하여 빌드한다. Windows에서는 Visual Studio C++ build tools와 MSVC Rust toolchain을 권장한다.

```sh
cargo build --manifest-path native/Cargo.toml --release --locked
cargo build --manifest-path native/core/Cargo.toml --release --locked --features bundled --bins
```

`native/target/release`의 `turnbook-mcp`, `turnbook-hook`과 `native/core/target/release`의 `turnbook-brain`, `turnbook-install`, `turnbook-uninstall`, `turnbook-view`, `turnbook-hub`를 같은 bin 폴더에 모은다(Windows는 `.exe`). [native Actions](https://github.com/goyohan0611-png/turnbook/actions/workflows/native.yml)의 성공한 동일 SHA 실행에서도 OS별 프로그램을 받을 수 있다. macOS/Linux는 실행 권한을 부여한다.

빈 임시 사용자 프로필에서 검증하려면 `TURNBOOK_HOME`뿐 아니라 `HOME`, Windows `USERPROFILE`·`APPDATA`·`LOCALAPPDATA`, XDG 경로와 앱별 config 경로도 격리해야 한다. 기존 실제 프로필에서 실험하지 않는다. 일반 설치는 bin의 `turnbook-install`로 앱 설정·모델·ORT·자동 시작·서비스를 준비하고, `turnbook-brain --service status`로 상태를 읽는다. 종료는 `turnbook-brain --service stop`, 제거는 `turnbook-uninstall`이다. MCP 앱은 같은 bin의 `turnbook-mcp`를 실행한다.

```json
{"core": true, "librarian": true, "librarian_save": true, "librarian_idle_minutes": 10}
```

`TURNBOOK_HOME/config.json`에 설정한다. 사서는 첫 요청에서 비동기로 준비하며 첫 요청·busy·기한 초과·미준비 교환·모델 실패에는 기존 검색 순서를 반환한다. `"librarian": false` 또는 `TURNBOOK_LIBRARIAN=0`은 재정렬을 끈다. 저장 관계는 `"librarian_save": false`로 별도 해제한다. 10분 동안 사용하지 않은 사서 세션은 해제된다. 재빌드 가능한 교환 테이블과 generation 검사를 추가하되 원문 turn·FTS·기존 DB 계약을 유지하며, 오래된 Python writer가 쓴 변경도 trigger로 재준비한다. newer-value 관계는 매우 높은 합성 검증 임계값을 넘는 경우만 보존하며 원문을 삭제하지 않는다.

## 배포 모델 판단

실제 제품 핀은 **librarian-round3 / 3차 epoch 2 INT8**이다. Python과 Rust는 [동일 manifest](../src/turnbook/librarian_manifest.json)를 읽는다. 개발본의 존재하지 않는 `v1.2.0` URL과 공개되지 않은 `export.json` 의존성을 제거하고, 기존 [공개 round3 release](https://github.com/goyohan0611-png/turnbook/releases/tag/librarian-round3)의 두 파일만 크기·SHA-256으로 검증한다. 이미 공개한 모델·토크나이저·라이선스 자산은 덮어쓰지 않는다. 출처·학습 자료·라이선스·기존 validation은 [모델 카드](librarian.md)를 따른다.

시간순 증거는 Stage 5 native 인수 → 교환 저장·128토큰 회상 → 관계 저장 → round3 공개 핀 → 보수적 newer-value → 지연 로딩·idle 해제 → round4·4b·5 연구다. 후속 연구 이름이 배포 승인을 뜻하지 않는다.

원 개발 snapshot의 참고점은 2026-11-09 `eb0a70b`(Stage 5), `34d4e63`(교환 저장), `0f27356`(회상), `6c2d543`(관계 저장), 2026-11-10 `8f26bb0`(핀), `3a73d24`(보수적 관계), `701905e`(지연 로딩), `865dd6b`(개발용 릴리스 URL)이다. 마지막 확인 HEAD는 2026-12-14 `52e3d2017029ab86056aea4cd655c38404d2a754`이며 이후 제품 소스 변경은 없었다. 이 식별자는 대조 근거이고 개발 이력을 공개 main에 병합했다는 뜻이 아니다.

- round4는 실제 자료 실험에서 개선을 입증하지 못했다.
- round4b는 학습·평가·변환을 완료했지만 동일 selection dev에서 FP32 77.78%, INT8 66.56%였다. AI Hub 승인 로컬 자료도 포함되어 파생 가중치 공개 조건을 확정하지 못했다. 제품에 채택하거나 새 공개 가중치로 업로드하지 않는다.
- final128은 best step 7,972 / epoch 2의 로컬 가중치가 있으나 요청한 3 epoch 종료와 코드가 종료 시 기록하는 `gold_selection`이 없고 최종 report·ONNX export·공개 조건 확인도 없다. `validation.json`은 이전 DATA 단계 검사이며 `no_training_performed=true`이므로 모델 검증으로 인용하지 않는다. 새 학습은 수행하지 않았다.

final128의 best와 last safetensors는 각각 470,594,652바이트이며 SHA-256은 둘 다 `0f1f8cae1988b398a2211e41255c32705f4ddd754cf59e8b35decaa31e2c7622`다. 파일 존재와 해시 확인은 학습 완료나 배포 승인으로 해석하지 않는다. 개발 디렉터리의 미커밋된 학습 재개 변경과 진행 중 실험은 제품 변경으로 채택하지 않았다.

후속 실험의 공개 가능한 집계는 [aggregate](../research/aggregate)에 둔다. 원문, 개인 대화, DB, 프로필, 로그, IP 연결정보, 비공개 프로젝트·학습 자료와 중간 가중치는 포함하지 않는다. aggregate의 과거 README는 해당 단계의 역사적 기록이며 링크된 로컬/private 자료가 공개되어 있다고 주장하지 않는다.

## 재현

Python 비교 driver와 설치된 제품의 실행 의존성은 구별한다. 공개 모델 다운로드·해시·실추론·off/missing fallback은 다음으로 확인한다.

```sh
python -m pip install -e . pytest
python scripts/check_librarian.py --native
python -m pytest tests -q
cargo test --manifest-path native/Cargo.toml --release --locked
cargo test --manifest-path native/core/Cargo.toml --release --locked --features bundled
python research/rust_fts_check.py
python research/rust_rerank_check.py
```

`scripts/check_librarian.py`는 공개 모델 두 파일을 임시 home에 다운로드하고 합성 한·영 입력으로 Rust/Python 점수를 비교한다. 캐시 파일 재사용은 `--source <directory>`로 지정한다. Python 없는 Windows 통합 인수는 `research/rust_no_python_check.py --tokenizer <Gemma tokenizer.json> --onnx <model_q4.onnx> --ort <onnxruntime.dll> --sqlite <sqlite3.dll> --zlib <zlib1.dll>`이다. 모델과 DLL은 공개 배포본을 사용하며 프로그램은 새 bin과 빈 프로필로 복사된다. 이 driver는 실패하는 native Python sentinel과 자식 프로세스 감시로 제품이 Python을 실행하지 않는지 검증한다. 역사적 [Stage 5 기록](design/rust.md)과 이번 검증 결과는 구별해 보고한다.

Actions의 프로그램으로 검사하려면 `--native-dir <artifact directory> --sentinel <python_sentinel.exe> --librarian-source <public round3 directory>`를 추가한다. sentinel은 `rustc native/core/examples/python_sentinel.rs -O -o python_sentinel.exe`로 만든다. 설치·통합 인수의 플랫폼별 실제 결과는 [검증 기록](native-validation.md)에 남긴다.
