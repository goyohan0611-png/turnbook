# 후속 사서 실험의 공개 집계

제품 배포 모델은 `librarian-round3`이다. 아래 기록은 채택된 새 가중치가 아니다.

| 단계 | 확인한 상태 | 공개 판단 |
| --- | --- | --- |
| round4 | 실제 자료 실험에서 제품 채택을 정당화할 개선 없음 | 기존 round3 유지 |
| round4b | `round3/top3/epoch2-step984` 선택, 학습·평가·변환 및 quantization audit 완료 | FP32 selection dev 77.78% → INT8 66.56%; AI Hub 파생 가중치 공개 조건 미확정으로 비배포 |
| round5 DATA | gold 2,211쌍, train 4,499쌍, selection 314쌍; split 검사 통과 | `validation.json`의 `no_training_performed`는 DATA 단계 상태 |
| round5 split128 | 회상 68문항 @1 26.5%, 비교 round4b 76.5% | 회상 회귀 진단이며 채택하지 않음 |
| round5 final128 | 요청 3 epoch 중 마지막 저장 7,972 step / epoch 2, 회상 dev 76.47% | 종료 시 `gold_selection`·최종 report·ONNX export 없음; 학습 완료·배포 가능 주장 안 함 |
| round5 gold 수동 점검 | 2026-12-14, 40쌍 중 명확한 오류 0, 경계 사례 3 | 모델 validation이 아니라 라벨 표본 점검 |

모델 SHA-256과 selection 점수 차이는 `librarian-round4b-20261110/quantization-check.json`에 보존했다. round5의 언어·데이터 출처·이용조건 조사는 `librarian-round5-20261111/licenses.json`에 있다. AI Hub는 승인된 로컬 이용만 확인되었고 원문·파생 텍스트를 공개하거나 외부 전송하지 않았다. 원문·사례별 출력·개인 식별정보·IP 연결정보·가중치를 이 디렉터리에 포함하지 않는다. 새 학습은 수행하지 않았다.
