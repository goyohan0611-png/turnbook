# 턴북

코딩 AI를 쓰면서 프로젝트나 대화를 옮길 때마다 같은 작업 규칙을 설명하고, 지난 결정의 이유를 찾으려고 예전 대화를 뒤지는 일이 반복됐다. 턴북은 그 기록을 내 컴퓨터에 모으고, 다음 대화에서 필요한 부분을 출처와 함께 찾아보려고 만든 개인 포트폴리오 프로젝트다.

“결제 DB는 왜 그걸로 정했지?”라고 물으면 지금 질문에는 DB 이름도, 결정 날짜도 없다. 예전 대화에는 같은 DB를 검토했다가 보류한 기록과 최종 결정이 함께 있다. 이때 필요한 대화가 후보에 잡혔는지, 보류한 기록보다 위에 왔는지, 결정 이유가 담긴 문장까지 AI에 전달됐는지를 하나씩 확인했다.

[실제 녹화](#실제-녹화) · [검색 실험](#검색-실험) · [LongMemEval 답변 평가](#longmemeval-답변-평가) · [로컬에서 재현하기](#로컬에서-재현하기)

## 실제 녹화

<div align="center">

<a href="https://raw.githubusercontent.com/goyohan0611-png/turnbook/main/demo/demo.gif"><img src="https://raw.githubusercontent.com/goyohan0611-png/turnbook/main/demo/demo.gif" alt="실제 녹화. Claude Code에서 내린 결정을 같은 PC의 Codex가 턴북에서 다시 찾는다." width="900"></a>

<sub>Claude Code(Opus 5.5, effort high)와 Codex(GPT-6.1-Sol, effort high)가 같은 기억을 쓰는 장면이다. 모델이 생각하는 구간은 빨리 감았다.</sub>

</div>

<details>
<summary>초기 MCP 회상 데모 보기</summary>

<p align="center"><a href="https://raw.githubusercontent.com/goyohan0611-png/turnbook/4534fe270ab1c78adefa301a8542e8984f7afa99/demo/demo.gif"><img src="https://raw.githubusercontent.com/goyohan0611-png/turnbook/4534fe270ab1c78adefa301a8542e8984f7afa99/demo/demo.gif" alt="초기 터미널 데모. 임시 저장소에 합성 대화를 수집한 뒤 새 MCP 세션에서 결정과 출처를 찾는다." width="760"></a></p>

당시 스크립트가 임시 저장소에서 합성 대화를 수집하고, 새 MCP 세션에서 `brain_context`를 호출한 결과를 녹화했다. [당시 데모 코드](https://github.com/goyohan0611-png/turnbook/blob/4534fe270ab1c78adefa301a8542e8984f7afa99/demo/record_demo.py)

</details>

<details>
<summary>초기 3D 기억 뷰어 녹화 보기</summary>

<p align="center"><a href="https://raw.githubusercontent.com/goyohan0611-png/turnbook/4211ae2d7296d35924d5260f51cf18630b560d48/demo/brain.gif"><img src="https://raw.githubusercontent.com/goyohan0611-png/turnbook/4211ae2d7296d35924d5260f51cf18630b560d48/demo/brain.gif" alt="초기 3D 기억 뷰어의 실제 작동 영상. 연결된 대화가 주제별로 색이 다른 군집을 이룬다." width="760"></a></p>

</details>

## 어떻게 동작하나

1. 백그라운드 수집기가 지원하는 코딩 도구의 로컬 대화 기록에서 새 메시지를 읽고, 시간과 프로젝트 범위를 붙여 SQLite에 기록한다.
2. 키워드와 [EmbeddingGemma Q4](research/bilingual_memory/SOURCES.md) 의미 검색으로 후보를 찾는다. 키워드는 파일명처럼 정확히 일치하는 표현을, 의미 검색은 같은 뜻을 다른 말로 물은 경우를 보완한다.
3. 사서를 설치하면 PyTorch로 미세조정한 다국어 MiniLM 교차 인코더가 질문과 후보 발췌를 함께 읽고 상위 10개의 순서를 다시 매긴다. CPU에서 INT8 ONNX로 실행하고, 모델이 없거나 시간이 초과되면 기존 순서를 쓴다. [사서 모델 카드](docs/librarian.md)
4. `brain_context`는 발췌에 시각과 출처를 붙여 MCP로 AI에 넘긴다. `brain_recall`로 원래 대화와 주변 메시지를 다시 열 수 있다.

## 검색 실험

### 근거가 어디서 빠졌는지 추적하기

실제 대화의 소규모 평가에서 후보 검색, 결합 순위, 발췌, AI가 읽는 맥락을 따로 기록했다. 새 한·영 구어체 질문 10건 중 근거를 놓친 5건을 추적하니, 2건은 키워드와 의미 검색 각각의 상위 100개에 없었다. 나머지 3건은 키워드로 찾았지만 결합 순위에서 상위 60개 밖으로 밀렸다. 의미 후보만 100개에서 150개로 늘렸을 때 1건을 복구했다.

질문에 생략된 대상을 직전 대화에서 끌어와 원래 질문과 함께 검색하면, 새 질문 9건에서 관련 턴이 AI의 맥락에 남은 경우는 7건에서 8건으로 늘었다. 답을 뒷받침하는 문구가 남은 경우는 7건으로 같았다. 같은 후보와 30,000자 한도에서 질문 단어가 겹치는 문장만 골랐더니 별도 10건의 근거 보존은 5건에서 1건으로 줄었다. 관련 대화를 찾고도 중요한 문장을 자를 수 있다는 걸 여기서 확인했다. [누락 추적과 질의·발췌 실험](research/turnbook_query_rewrite/REPORT.ko.md)

### 임베딩 모델 고르기

먼저 공개 LoCoMo 대화 4개를 한국어로 옮겨, 같은 582문항을 원문과 번역본에 각각 적용했다. 모델마다 질문이 속한 대화의 모든 턴을 의미 유사도만으로 정렬했다. 아래 **Hit@30**은 정답 근거 턴을 하나라도 상위 30개에서 찾은 질문 비율이다. 영어와 한국어를 서로 바꿔 묻는 조건도 따로 셌다. 이 결과에서 한국어와 교차언어 회수가 특히 약했던 모델을 확인했고, 비교한 세 모델 가운데 네 조건에서 모두 가장 높았던 EmbeddingGemma Q4를 기본 모델로 골랐다. 로컬 CPU에서 실행할 수 있는 4비트 ONNX 형식이다. [당시 결과](research/runs/graph-v9.21-korean/embed_probe_cross.txt) · [평가 코드와 모델 버전](research/embed_probe.py)

![LoCoMo 582문항의 Hit@30. EmbeddingGemma Q4는 영어 90.2%, 한국어 86.9%, 한→영 87.8%, 영→한 88.1%다.](demo/embedding-locomo.png)

| 임베딩 모델 | 영→영 | 한→한 | 한→영 | 영→한 |
| --- | ---: | ---: | ---: | ---: |
| 다국어 MPNet INT8 | 75.6% | 67.5% | 70.6% | 71.6% |
| multilingual-e5-small ONNX | 80.4% | 81.3% | 67.4% | 74.1% |
| EmbeddingGemma Q4 | **90.2%** | **86.9%** | **87.8%** | **88.1%** |

### 생략 표현과 비슷한 오답을 학습에 넣기

- **한국어·영어 문단 검색**에는 MIRACL의 질문, 위키백과 관련 문단, 비관련 판정을 썼다. 질문 일부의 이름을 지시어나 대명사로 바꿔 직전 문맥을 읽어야 대상을 알 수 있게 했다.
- **영어 후속 질문**에는 CANARD의 문맥 의존형 질문과 QuAC의 근거 문단을 연결했다. 학습과 평가에는 서로 다른 기사를 쓰고, 어휘가 비슷한 다른 기사를 오답으로 넣었다.
- **한국어 구어체와 교차언어**에는 공개 NASA·JPL 임무 사실을 영어로 요약하고 한국어로 번역해 보탰다. “그래서 왜 끝났어?”라는 같은 질문에 앞서 언급한 임무에 따라 답이 달라지게 했다. 비슷한 탐사 임무나 종료 이유를 오답으로 붙였고, 이름을 빼고 단서만 준 질문도 만들었다. 한 임무의 원문·번역·질문 변형은 같은 분할에 뒀다. [자료 출처와 이용조건](research/bilingual_memory/SOURCES.md) · [한·영 합성 예시](research/bilingual_memory/nasa_examples.jsonl)

PyTorch에서 `multilingual-e5-small`의 마지막 두 층만 열고, 질문과 관련 문단의 코사인 점수가 어려운 오답보다 높아지도록 CPU로 2에폭 학습했다. 학습 174문항, 평가 148문항 중 정답 문단이 있는 136문항을 순위 평가에 썼다. 한→한 40개, 영→영 64개, 한→영 16개, 영→한 16개다. 근거 언어를 지정한 뒤 같은 언어의 고정 후보 전부(한국어 174개, 영어 207개)를 순위화했다. [학습·평가 보고서](research/bilingual_memory/REPORT.md)

![고정 136문항의 독립형 검색어 비교. E5 학습 뒤 Recall@10은 94.5%에서 97.4%로, MRR@10은 80.3%에서 79.6%로 바뀌었다. Gemma Q4는 각각 99.6%, 85.9%였다.](demo/embedding-training.png)

| 모델 · 동일한 독립형 검색어 | Recall@10 | Recall@30 | MRR@10 |
| --- | ---: | ---: | ---: |
| multilingual-e5-small 초기 모델 | 94.5% | 98.2% | 80.3% |
| multilingual-e5-small · PyTorch 2에폭 | 97.4% | 98.2% | 79.6% |
| EmbeddingGemma Q4 | **99.6%** | **99.6%** | **85.9%** |

**Recall@K**는 판정된 관련 문단 중 상위 K개에서 회수한 비율의 질문별 평균이다. **MRR@10**은 첫 관련 문단의 역순위를 평균한 값이며, 10위까지 없으면 0으로 센다. E5는 독립형 검색어에서 상위 10개에 근거를 더 많이 넣었지만 MRR@10은 내려갔다. 고정 후보의 근거 언어를 미리 알고 시작했고 모델별 토큰 한도는 E5 192, Gemma 256이었다. 고정 후보군의 교차언어 표본은 방향마다 같은 8개 임무에서 나왔다. [조건과 실패 사례](research/bilingual_memory/REPORT.md#해석-범위)

![E5의 질의 유형·교차언어·벡터 정규화 비교. 학습 뒤 직전 문맥의 한→영 MRR@10은 21.6%에서 13.4%로, 영→한은 47.6%에서 49.4%로 바뀌었다.](demo/embedding-context.png)

| 동일한 E5 평가 조건 · MRR@10 | 초기 모델 | PyTorch 2에폭 |
| --- | ---: | ---: |
| 전체 136문항 · 질문만 | 37.1% | 36.4% |
| 전체 136문항 · 직전 문맥 | 69.3% | 67.4% |
| 전체 136문항 · 독립형 검색어 | 80.3% | 79.6% |
| 한→영 16문항 · 직전 문맥 | 21.6% | 13.4% |
| 영→한 16문항 · 직전 문맥 | 47.6% | 49.4% |

초기 E5에 직전 문맥을 주고 독립형 검색어로 바꿨을 때의 변화가 이 미세조정보다 컸다. 같은 초기 E5와 독립형 검색어로 136문항을 다시 비교했을 때, 벡터 내적을 쓴 MRR@10은 62.1%, L2 정규화한 코사인 점수는 80.3%였다. 한→영에서는 학습 뒤 적외선 우주망원경 스피처의 정답 근거가 10위에서 13위로 밀리고, 수성 탐사선 메신저가 1위에 오르기도 했다. [벡터 정규화와 문맥 전환 실험](research/bilingual_memory/REPORT.md#e5-벡터-정규화)

### 사서가 후보의 순서를 바꾸는 방법

**초기 모델과 실행 한도.** MiniLM, GTE, BGE, Qwen 계열을 로컬 CPU 자원 기준으로 검토했다. 2026-11-09 합성 비교에서 GTE는 별도 런타임 프로세스의 상주 메모리 증가 한도(300 MB)를 넘겼고, BGE·Qwen은 자원 기준을 넘겨 전체 측정을 마치지 않았다. 공개 초기 MiniLM INT8에 원래 SentencePiece 토크나이저를 쓴 설정은 상주 메모리 증가가 약 202 MB였다. 800자 후보 10개, 입력 128토큰 조건에서 한국어·영어 처리 시간의 표본 p95가 각각 0.89초, 0.91초였다(언어별 3회, 동일 PC의 다른 작업과 겹침). 후보 30개에서는 두 언어 모두 1초 기준을 넘겼다. 이 측정을 바탕으로 공개 다국어 MiniLM과 후보 10개·128토큰 설정을 골랐다. [공개 초기 모델과 배포 설정](docs/librarian.md#체크포인트와-출처)

**2차와 3차 체크포인트.** MiniLM을 가상의 한국어·영어·영어 기술 용어가 섞인 한국어 대화로 미세조정했다. 같은 주제의 다른 날짜나 값, 정정 전후의 값, 사용자 요청과 직후 답변을 같이 읽어야 풀리는 예시를 넣었다. 질문의 정답과 오답이 같은 대화 교환에 들어간 행, 128토큰 안에서 관련성을 판정하기 어려운 행을 제외했다. 회상 3,408문항과 저장 관계 2,015쌍으로 학습했고, 합성 검증의 회상 1위 적중률과 저장 관계 4분류 정확도의 평균으로 3차 2에폭을 골라 INT8로 변환했다. 현재 검색은 회상 관련성 점수를 쓴다. [학습 데이터와 체크포인트 선택](docs/librarian.md#체크포인트와-출처)

![사서 2차·3차 INT8 비교. 같은 후보 10개를 두고 미학습 분야 284문항의 Top1이 89.8%에서 93.3%로 올랐고, 기존 격리 377문항의 Top3는 97.3%에서 96.6%로 내려갔다.](demo/librarian-checkpoints.png)

| 한·영·혼용 합성 평가 | 지표 | 2차 INT8 | 3차 INT8 |
| --- | --- | ---: | ---: |
| 합성 시험 122문항 | Top1 | 91.8% | 91.8% |
| 미학습 분야 284문항 | Top1 | 89.8% | 93.3% |
| 기존 격리 분야 377문항 | Top1 | 87.0% | 87.0% |
| 기존 격리 분야 377문항 | Top3 | 97.3% | 96.6% |

**Top1·Top3**는 정답 교환이 각각 1위, 3위 이내에 든 질문의 비율이다. 두 모델에 정답이 포함된 같은 합성 후보 10개와 128토큰 상한을 적용했다. 실제 검색에서는 대화 교환 전체 대신 턴 발췌를 읽는다. 학습 때 함께 실험한 저장 관계 분류도 별도 합성 진단에서 보존할 내용이 없는 교환 13쌍 중 1쌍만 맞혔다. [INT8 평가 및 제품 입력의 차이](docs/librarian.md#실험-결과와-한계)

**같은 질문에서 사서 끄기·켜기.** 임시 SQLite에 합성 대화 4건을 넣고, 영어 질문 “When did the Orchid bridge reopen?”을 같은 검색 한도와 30,000자 발췌 한도에서 반복했다. 두 설정 모두 같은 4건을 반환했다. EmbeddingGemma Q4가 후보에 올린 한국어 정답은 사서를 끄면 4위, 3차 INT8 사서를 켜면 3위였다. 질문을 그대로 담은 색인 기록이 두 설정 모두 1위였고 영어 정답은 2위를 유지했다. 사서 파일이 없을 때는 끈 상태의 순서가 다시 나왔다. 이 대조는 영어 질문 1건의 순위 변화다. 최종 답변 정확도의 온·오프 차이를 계산할 동일 조건의 전체 채점은 확보하지 못했다. [실행 코드](research/turnbook_query_rewrite/demo_librarian.py) · [제품 경로 기록](docs/librarian.md#실행)

## LongMemEval 답변 평가

이전 공개 릴리스 **0.10.0**의 답변 평가다. 영어 LongMemEval_S 500문항에서 질문마다 약 50개의 과거 대화 세션을 검색하고, 추려 낸 근거를 gpt-5-mini에 전달했다. 공식 gpt-4o-2024-08-06 채점기로 맞힌 답변을 세고 미응답도 500문항의 오답에 포함했다. 두 실행 모두 당시 EmbeddingGemma Q4 검색과 기존 학습 가중치를 사용했고, 근거 묶음의 문자 한도를 바꿨다. 저장 단계에서 사용한 모델 토큰은 두 실행 모두 0이다. [벤치마크 조건](docs/benchmarks.md#longmemeval_s-answer-accuracy-500-questions) · [LongMemEval 원 출처](https://github.com/xiaowu0162/LongMemEval)

![이전 0.10.0의 영어 LongMemEval_S 500문항 답변 정확도. 근거 묶음 중앙값 3.1천 토큰에서 91.8%, 25.1천 토큰에서 93.0%였다.](demo/longmemeval-answers.png)

| 당시 근거 묶음 한도 | 문항당 토큰 중앙값 | 최종 답변 정확도 |
| --- | ---: | ---: |
| 15,000자 | 3,119 | **91.8% (459/500)** |
| 120,000자 | 25,093 | **93.0% (465/500)** |

기본 설정은 v7.0 이후 검색 설정 조정에서 보류해 둔 문항 380개 중 346개를 맞혔다. 당시 검색 가중치의 학습에는 LoCoMo와 LongMemEval이 쓰였다. 그 가중치를 빼고 단순 순위 결합을 쓴 당시 실험은 435/500이었고, 메시지마다 붙는 훅의 짧은 힌트만 사용한 별도 실험은 307/500이었다. [기본 실행](research/runs/graph-v9.14-full500-mpnet8-gemma/comparison.json) · [120,000자 실행](research/runs/graph-v9.14-full500-mpnet8-gemma-c120k/comparison.json) · [단순 순위 결합](research/runs/graph-v9.14-full500-mpnet8-norerank/official-judge-report.json) · [훅 실행](research/runs/graph-v9.14-full500-mpnet8-hook/official-judge-report.json)

## 로컬에서 재현하기

새 가상 환경에서 아래 명령을 실행하면 실제 두 모델을 내려받아 합성 대화만 담은 임시 SQLite 데이터베이스에서 사서를 끄고 켠 경우를 확인할 수 있다. 모델 추론은 로컬 CPU에서 실행된다.

```bash
python -m pip install -e ".[librarian]"
python research/turnbook_query_rewrite/demo_librarian.py
```

기존 턴북 검색에 사서를 연결하려면 `python -m turnbook.librarian_assets`로 체크섬이 고정된 모델 파일을 설치한다. `TURNBOOK_LIBRARIAN=0`으로 끌 수 있다. [E5 실험 재현](research/bilingual_memory/REPORT.md#실행과-재현) · [그래프 생성 코드](demo/plot_readme_results.py) · [Apache 2.0 라이선스](LICENSE) · [모델 고지](docs/librarian-NOTICE.txt)
