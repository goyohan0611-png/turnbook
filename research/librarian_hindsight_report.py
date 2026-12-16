"""Korean report and machine-readable decision, without loading any model."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from librarian_hindsight_compare import HERE, OUT, REF, ROOT, SPLITS, read, sha, write


def pct(value):
    return '—' if value is None else f'{value * 100:.1f}'


def build():
    provenance = read(OUT / 'provenance.json')
    original = read(REF / 'report.json')
    fit_sha = sha(HERE / 'librarian_units_fit.py')
    baseline = original['evaluations']['round3']
    assert fit_sha == baseline['evaluation_script_sha256'], 'C_REUSE_REQUIRES_IDENTICAL_EVALUATOR'
    assert baseline == read(REF / 'evaluation-round3.json')
    assert original['speed']['round3'] == read(REF / 'speed-round3.json')
    assert sha(REF / 'weights/onnx/model.int8.onnx') == baseline['model_sha256']
    import onnx
    model = onnx.load(str(OUT / 'weights/hs/onnx/model.onnx'))
    write(OUT / 'onnx-inspection.json', {
        'opsets': {x.domain: x.version for x in model.opset_import},
        'operations': dict(Counter(n.op_type for n in model.graph.node)),
        'initializers_by_dtype': dict(Counter(onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer)),
        'largest_initializers': [{'name': t.name, 'shape': list(t.dims), 'dtype': onnx.TensorProto.DataType.Name(t.data_type)}
            for t in sorted(model.graph.initializer, key=lambda t: len(t.raw_data), reverse=True)[:8]],
        'inputs': [i.name for i in model.graph.input], 'outputs': [i.name for i in model.graph.output]})
    del model
    for path, digest in provenance['reference'].items():
        assert sha(REF / path) == digest, f'REFERENCE_CHANGED:{path}'
    evaluations = {arm: read(OUT / f'evaluation-{arm}.json') for arm in ('minilm', 'hs')}
    speeds = {arm: read(OUT / f'speed-{arm}.json') for arm in ('minilm', 'hs')}
    assert all(r['complete'] for r in evaluations.values())
    for result in [*evaluations.values(), *speeds.values()]:
        assert result['script_sha256'] == sha(HERE / 'librarian_hindsight_compare.py')
    for source in provenance['files'].values():
        for f in source['files']:
            assert sha(ROOT / f['path']) == f['sha256'], f"MODEL_OR_SOURCE_CHANGED:{f['path']}"
    evaluations['round3'], speeds['round3'] = baseline, original['speed']['round3']
    for split in SPLITS:
        for arm in ('minilm', 'hs'):
            for task in ('recall', 'save'):
                got = evaluations[arm]['splits'][split][task].get('all', {}).get('n', 0)
                expected = baseline['splits'][split][task].get('all', {}).get('n', 0)
                assert got == expected, f'DENOMINATOR_CHANGED:{arm}:{split}:{task}'
    gate = {f'recall_{split}_at1_ge_minilm': evaluations['hs']['splits'][split]['recall']['all']['@1'] >=
            evaluations['minilm']['splits'][split]['recall']['all']['@1'] for split in ('unseen', 'old_heldout')}
    gate['resident_total_le_300_decimal_MB'] = speeds['hs']['resident_peak_bytes'] <= 300_000_000
    gate['top10_median_le_1s_all_languages'] = all(v['median_seconds'] <= 1 for v in speeds['hs']['recall'].values())
    passed = all(gate.values())
    decision = {'conditions': gate, 'passed': passed,
        'action': 'fine_tune_required' if passed else 'stop_after_comparison_no_training',
        'selection_data': 'Thresholds: synthetic dev only; gate uses unseen/old_heldout as explicitly requested; no epoch/training selection performed',
        'ram_unit': 'decimal MB (1,000,000 bytes), matching round3 report',
        'resident_total_bytes': speeds['hs']['resident_peak_bytes'],
        'failed_conditions': [k for k, v in gate.items() if not v]}
    report = {'complete': not passed, 'decision': decision, 'provenance': provenance,
        'environment': json.loads((OUT / 'environment.json').read_text(encoding='utf-8-sig')),
        'tokenizer_parity': read(OUT / 'tokenizer-parity.json'),
        'compact_hs_assets': {name: {'sha256': sha(OUT / 'weights/hs' / name),
                                   'bytes': (OUT / 'weights/hs' / name).stat().st_size}
                             for name in ('compact.model', 'compact.special.json')},
        'tokenizer_profiles': {arm: {kind: read(OUT / f'tokenizer-profile-{arm}-{kind}.json')
             for kind in ('compact', 'hf')} for arm in ('minilm', 'hs')},
        'evaluations': evaluations, 'speed': speeds,
        'round3_reuse': {'source': str((REF / 'report.json').relative_to(ROOT)), 'source_sha256': sha(REF / 'report.json'),
            'metrics': 'All round3 recall/save and speed/RAM figures reused verbatim; no round3 rerun',
            'evaluator_sha256': fit_sha, 'code_identity_verified': True,
            'model_sha256': baseline['model_sha256'],
            'same_runtime_path': 'librarian_units_fit.Runtime + original CompactTokenizer + int8 ONNX, batch1, 128 tokens; speed original SP path',
            'new_arm_runtime': 'Same ORT options and loop, separate subclass-free runtime; MiniLM original CompactTokenizer, hs reconstructed SentencePiece BPE'},
        'safety': {'training_performed': False, 'weights_committed': False, 'published': False,
            'external_benchmark_content_loaded': False, 'codex_calls': 0,
            'one_model_process_at_a_time': True, 'frozen_reference_modified': False},
        'scripts': {name: sha(HERE / name) for name in ('librarian_hindsight_compare.py',
                    'librarian_hindsight_tokenizer.py', 'librarian_hindsight_report.py')}}
    report['measurement_history'] = {'hs_speed_repeated_once': True,
        'reason': 'Tokenizer-only profiling was launched before the first speed process completion was confirmed; reran speed in an otherwise sequential phase loop',
        'first_hs_speed_resident_peak_bytes': 300900352,
        'first_hs_speed_resident_delta_peak_bytes': 258465792,
        'first_hs_speed_top10_medians_seconds': {'ko': 0.25668369999038987, 'en': 0.23206730000674725, 'mixed': 0.45076539998990484},
        'deciding_measurement': 'speed-hs.json (second run); both observed totals exceed 300,000,000 bytes'}
    write(OUT / 'report.json', report)
    names = {'minilm': '(a) mmarco zero-shot', 'hs': '(b) hs-rerank-1 zero-shot', 'round3': '(c) round3 int8'}
    lines = ['# hs-rerank-1 대 사서 round3: 고정 입력 비교', '',
        ('**판정: fine-tune 조건 충족 — 후속 학습 필요.**' if passed else '**판정: 조건 미충족으로 비교 후 중단. hs-rerank-1 학습·내보내기는 수행하지 않았다.**'), '',
        '실패 조건: ' + (', '.join(decision['failed_conditions']) or '없음') + '.', '',
        '## 평가 조건', '',
        '`librarian-units-round3-20261109`(완료 커밋 b457214)의 준비된 `first`/`second` 문자열·후보 순서·라벨을 그대로 읽었다. '
        '후보는 정답을 포함한 TOP10이며 질문·특수 토큰을 합친 상한은 128이다. @1/@3/@5는 정답을 포함하는 조건부 재정렬 성공률이며 실제 검색 재현율이나 최종 답 정확도가 아니다.', '',
        '회상은 batch1·2스레드, 저장은 batch1·1스레드, ORT SEQUENTIAL·intra/inter spinning off·BelowNormal(16384)이다. '
        '새 모델은 같은 ORT 옵션·동일 배치 루프를 사용했다. 문자열은 모델마다 다시 준비하지 않았고 각 모델의 토큰화 후 128 상한만 적용했다. '
        '저장은 원본 `round2_relations`, `thresholds_from_dev`, `baseline_predictions`, `save_metrics`를 그대로 호출했다. '
        'newer_value/same_task/throwaway 질의 3개의 점수에서 synthetic dev만으로 고른 임계값을 뺀 최대 마진을 쓰고 모두 음수이면 unrelated다. '
        '관계 설명과 양쪽 텍스트도 총 상한에 포함하며 원래 `prepared_pair`의 4특수토큰 예산을 유지한다(HS는 실제 특수토큰 3개여서 최대 127).', '',
        '(c)는 원본 `report.json`의 평가·속도·RAM 수치를 그대로 재사용했다. 현재 `librarian_units_fit.py` SHA-256이 당시 evaluator SHA-256과 일치하고 '
        '`evaluation-round3.json`·`speed-round3.json`이 report 안의 객체와 같음을 확인했다. '
        '동일한 int8 ONNX·원본 SentencePiece·128토큰·batch1 실행 경로다. (a)/(b)는 이번 실측이다. '
        '원본 (c) 정확도 evaluator의 threads 메타데이터는 2이며, 원본 속도는 회상 2/저장 1이다. 이번 (a)/(b)는 저장 정확도도 1스레드로 측정했다. '
        '(c)의 저장은 학습된 5출력 중 4관계 argmax 1회, (a)/(b)의 저장은 zero-shot 관계 질의 3회다.', '',
        '## 회상', '', '| 분할 | 모델 | n | @1 % | @3 % | @5 % |', '|---|---|---:|---:|---:|---:|']
    for split in ('dev', 'test', 'unseen', 'old_heldout'):
        for arm in names:
            m = evaluations[arm]['splits'][split]['recall']['all']
            lines.append(f"| {split} | {names[arm]} | {m['n']} | {pct(m['@1'])} | {pct(m['@3'])} | {pct(m['@5'])} |")
    lines += ['', '## 저장 4관계', '',
        '아래 관계별 값은 해당 정답 관계의 재현율이다. binary one-vs-rest 정확도·해당 분할의 다수 클래스 기준·혼동행렬·언어/도메인별 지표는 `report.json`에 전부 남겼다. '
        '정답이 0개인 old_heldout throwaway는 측정할 수 없으므로 —로 표시했다.', '',
        '| 분할 | 모델 | n | 4분류 % | newer_value % | same_task % | throwaway % | unrelated % | macro % |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in SPLITS:
        for arm in names:
            m = evaluations[arm]['splits'][split]['save']['all']
            rates = ' | '.join(pct(m['per_relation'][label]['accuracy']) for label in ('newer_value', 'same_task', 'throwaway', 'unrelated'))
            lines.append(f"| {split} | {names[arm]} | {m['n']} | {pct(m['accuracy'])} | {rates} | {pct(m['macro_relation_accuracy'])} |")
    lines += ['', '## TOP10 속도와 상주 RAM', '',
        '언어별 synthetic dev 최초 3문항×3회(9개 관측), 각 언어 워밍업 1회, inclusive p95다. '
        '회상 시간은 저장된 준비 문자열의 토큰화와 TOP10 추론을 포함한다. 최초 로드·단위 준비는 제외한다. '
        '저장은 원래 dev 최초 30쌍을 쓰며 관계 질의 3개 전체 시간이다. 저장 처리 사이에는 CPU 시간/벽시계 0.36 core를 목표로 쉰다. '
        '각 arm은 독립 프로세스이며 모델 세션은 회상 종료 후 해제하고 저장용 1스레드 세션을 순차 로드했다. '
        'RAM은 원본과 같이 자료를 읽고 해제한 뒤 모델 로드 전 RSS를 기준으로, 로드 후 및 각 회상/저장 처리 뒤 샘플한 상주 최대다. '
        '짧은 로드 중 순간 peak 전체를 연속 샘플링한 값은 아니다. 전체 RAM에는 Python/ORT가 들어가며 MB는 십진수다.', '',
        '| 모델 | 언어 | TOP10 중앙값 s | p95 s | 상주 증가 MB | 전체 상주 MB |', '|---|---|---:|---:|---:|---:|']
    for arm in names:
        s = speeds[arm]
        for lang, t in s['recall'].items():
            lines.append(f"| {names[arm]} | {lang} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | {s['resident_delta_peak_bytes']/1e6:.3f} | {s['resident_peak_bytes']/1e6:.3f} |")
    lines += ['', '| 모델 | 저장 중앙값 s | 저장 p95 s | paced core | 대기 core | 가중치 MB |', '|---|---:|---:|---:|---:|---:|']
    for arm in names:
        s = speeds[arm]
        lines.append(f"| {names[arm]} | {s['save']['median_seconds']:.3f} | {s['save']['p95_seconds']:.3f} | {s['save']['paced_core_fraction']:.3f} | {s['idle_core_fraction']:.4f} | {s['weights_bytes']/1e6:.3f} |")
    lines += ['', '## 토크나이저 경로와 일치 검증', '',
        'MiniLM은 round3의 원본 SentencePiece 경로다. HS의 HF 파일은 Gemma 계열 256,000 어휘 BPE이며 별도 SentencePiece 모델 파일은 두 HF 저장소에 없다. '
        '고정 HF `tokenizer.json`의 전체 어휘 ID와 merge-result 우선순위를 보존한 SentencePiece BPE를 연구 폴더에서 결정적으로 복원했다. '
        '공백 정규화·특수 토큰·최장 우선 절단·pair 특수 토큰을 구현했고, tab의 HF 표기를 위한 도달 불가능한 추가 byte fallback ID는 기존 226으로 매핑했다. '
        '어휘를 제거하거나 평가 입력에 맞춰 ID를 사전 캐시하지 않았다. 런타임은 매번 원문을 토큰화한다.', '',
        'HS/MiniLM 각각 실제 평가 쌍 14,776개(회상 9,640 + 직접 저장 1,284 + 관계 질의 3,852)에서 '
        'IDs·attention mask·type IDs 불일치 0건이다. 관계 질의 절단에 쓰는 무절단 텍스트 29,552개도 각 arm에서 ID 불일치 0건이다. '
        '속도 입력은 이 검증 집합의 부분집합이다. 이는 전체 Unicode에 대한 동등성 주장이 아니다.', '',
        '| 모델 | 토크나이저 | 별도 프로세스 상주 증가 MB | 전체 MB |', '|---|---|---:|---:|']
    for arm in ('minilm', 'hs'):
        for kind in ('hf', 'compact'):
            s = report['tokenizer_profiles'][arm][kind]
            lines.append(f"| {arm} | {kind} | {s['increase_bytes']/1e6:.3f} | {s['total_bytes']/1e6:.3f} |")
    lines += ['', '측정한 동일-ID 경로 중 가벼운 compact 경로를 최종 비교에 사용했다. 토크나이저 단독 RAM과 모델 포함 RAM은 별도 지표다.', '',
        '## 모델 출처·라이선스·해시', '',
        '정확한 공개 저장소는 `hindsight-ai/hs-rerank-1`이다. `vectorize-io/hs-rerank-1` API는 HTTP 401을 반환했다. '
        '공개 카드가 `vectorize-io/hindsight` 프로젝트와 위 HF 이름을 직접 연결한다. HS와 기반 `jhu-clsp/mmBERT-small`의 '
        '고정 revision README 앞부분에 모두 MIT가 선언되어 있다. 두 HF 저장소에는 별도 LICENSE 파일이 없다. '
        'Hindsight 프로젝트의 MIT 전문은 고정 GitHub 커밋으로 별도 보관했다(프로젝트 코드의 라이선스 증거이며 모델별 선언과 구분한다). '
        'MIT 저작권·허가 고지는 재배포물에 보존해야 한다. MiniLM은 기존 고정 카드의 Apache-2.0 증거를 재사용한다.', '',
        '기반 카드의 모델 표는 토크나이저 원류를 Gemma 2로 명시한다. 두 HF 저장소에는 토크나이저별 별도 라이선스 문서가 없으므로, '
        '이번에 확인한 MIT 범위는 각 저장소가 배포 카드에서 선언한 라이선스다. 토크나이저 원류에 별도 MIT 전문이 있다는 뜻은 아니다.', '',
        'HS `onnx/model.onnx`를 변환 없이 사용했다. 실제 ONNX를 검사하면 **어휘 테이블 UINT8, transformer MatMul FLOAT**인 혼합 정밀도이며 '
        '전체 MatMul int8 모델이라고 부를 수 없다. 공식 카드의 int8 export 표현과 실제 저장 형식을 구분한다. 연산·dtype·입출력은 `onnx-inspection.json`에 기록했다.', '',
        '| 출처 | revision | 파일 | bytes | SHA-256 |', '|---|---|---|---:|---|']
    for key, source in provenance['files'].items():
        for f in source['files']:
            lines.append(f"| {source['repo']} | {source['revision']} | {f['path']} | {f['bytes']} | `{f['sha256']}` |")
    lines += ['', '준비 입력·원본 보고서·스크립트·복원 토크나이저·라이선스 파일 해시와 URL은 `provenance.json`, `tokenizer-parity.json`, `report.json`에 있다. '
        '실행한 원본 run 파일은 수정하지 않았다. weights/는 git에서 제외했고 가중치·모델 파일은 커밋하지 않는다.', '',
        '## 중단 결정과 한계', '',
        f"HS 전체 상주 {speeds['hs']['resident_peak_bytes']/1e6:.6f} MB, 한도 300.000000 MB. 최종 판정은 반올림 전 바이트와 회상 비율을 비교했다.", '',
        'fine-tune은 네 조건의 AND가 참인 경우에만 허용된다. 하나라도 거짓이면 비교 후 중단한다. '
        '이번에는 학습·epoch 선택·학습 모델 int8 내보내기를 수행하지 않았다. LongMemEval/LoCoMo 원문은 읽지 않았고 '
        'unseen·HELD_OUT·probe를 학습이나 epoch 선택에 사용하지 않았다. probe는 저장 평가 전용이다. '
        'synthetic dev는 threshold 선택에 사용되어 독립 평가가 아니며 dev/test는 참고 지표다. '
        '속도 n=9와 RAM 경계 근처 값은 다른 PC나 제품 프로세스의 보장을 뜻하지 않는다.', '',
        '첫 HS 속도 실행의 종료 확인 전에 토크나이저 단독 프로파일을 시작했으므로, 이후 모델 작업 전체를 순차 루프로 묶어 속도를 한 번 다시 측정했다. '
        '첫 전체 RAM도 300.900352 MB로 한도를 넘었다. 최종 표는 두 번째 실행이며 최초 관측 요약은 `report.json/measurement_history`에 보존했다.', '',
        '## 재현', '', '```powershell', 'python -X utf8 research/librarian_hindsight_compare.py prepare',
        'python -X utf8 research/librarian_hindsight_compare.py parity',
        "foreach ($arm in @('minilm','hs')) {",
        '  python -X utf8 research/librarian_hindsight_compare.py tokenizer_profile --arm $arm --kind hf',
        '  python -X utf8 research/librarian_hindsight_compare.py tokenizer_profile --arm $arm --kind compact',
        '  python -X utf8 research/librarian_hindsight_compare.py speed --arm $arm',
        '  python -X utf8 research/librarian_hindsight_compare.py evaluate --arm $arm', '}',
        'python -X utf8 research/librarian_hindsight_report.py', '```', '',
        '순차 실행하며 동시에 다른 모델 프로세스를 띄우지 않는다. `prepare`는 현재 HF main을 새로 고정하므로 '
        '기존 실험 폴더에 다시 실행하지 않는다. 동일 역사 실행 재현은 기존 provenance의 revision과 로컬 해시를 사용해야 한다. '
        '평가 체크포인트는 모델·스크립트 해시가 같을 때만 재개된다. 기존 데이터 파일은 읽기 전용 참조다.', '']
    (OUT / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
