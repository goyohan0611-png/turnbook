"""Korean report with the exact round3 table layout and no source text."""
from __future__ import annotations
from collections import Counter
from librarian_round4b_data import OUT,PRIVATE,PRIOR,LANGS,LABELS,read,rows
from librarian_round4b_extract import write
from librarian_round4b_sources import digest


def percent(v):
    return '—' if v is None else f'{100*v:.1f}'


def legacy_report():
    names=('round2','round3','round4b')
    ev={n:read(OUT/f'evaluation-{n}.json') for n in names}
    assert all(v['complete'] for v in ev.values())
    train,manifest,audit,export=[read(OUT/(n+'.json')) for n in ('train','manifest','audit','export')]
    replay=read(OUT/'replay-audit.json')
    assert replay['complete']
    audit=audit|{'cells':audit['cells']|replay['cells']}
    speed={n:read((OUT if n=='round4b' else PRIOR)/f'speed-{n}.json') for n in names}
    candidates=read(OUT/'structural-candidates.json')
    previous_hash=read(OUT/'native-mixed-integration.json')['old_audit_sha256']
    history_matches=[p for p in PRIVATE.rglob('audit.json') if digest(p)==previous_hash]
    assert len(history_matches)==1,'PREVIOUS_AUDIT_PROVENANCE_MISSING'
    previous=read(history_matches[0])
    assert previous['audit_method']=='source-provenance-v2'
    rejected={k:v for k,v in previous['cells'].items() if not v['retained']}
    write(OUT/'audit-rejected-cells.json',{'audit_sha256':previous_hash,'method':previous['audit_method'],
        'stage':'before native mixed integration and AST recall rule replacement','cells':rejected,
        'old_templates_remain_excluded':True,'original_calls_included_in_final_budget':True})
    write(OUT/'report.json',{'complete':True,'evaluations':ev,'train':train,'manifest':manifest,'audit':audit,
                            'replay_audit':replay,'export':export,'speed':speed,'published':False})
    lines=['# 사서 round 4b: 구조 라벨 규모 확장 실험','',
        f"최종 선택: `{train['selected_epoch']}`. 영어·한국어 동등 가중 선택 dev 점수는 {percent(train['best_dev_score'])}%다. "
        '모든 초기값×학습 조건을 실제로 학습한 뒤 OASST 영어와 AI Hub Validation 한국어만으로 선택했다.','',
        '단위는 사용자 발화와 직후 응답 한 교환이며, 입력 상한은 특수 토큰을 포함한 128토큰, 출력은 회상 관련성과 '
        'newer_value·same_task·throwaway·unrelated의 5개다. 회상 @1/@3/@5는 정답이 포함된 후보 10개 안의 순위 정확도이며 '
        '검색기 회수율이나 최종 답변 정확도는 아니다.','',
        'AI Hub 원문과 파생 텍스트는 로컬에서만 읽었고 외부 모델 감사에 0개를 전송했다. 해당 출처의 감사 수치는 '
        '독립된 로컬 규칙의 자기 일관성 검사 결과이며 사람의 의미 정확도 측정으로 해석하지 않는다. 다른 공개 출처는 '
        '출처×관계별 2% 이상을 별도 Codex 호출로 블라인드 감사했고, 일치율 90% 미만인 조합은 통째로 제외했다.','',
        '## 확보량과 감사','',
        '| 출처 / 분할 / 언어 | 단위 n |','|---|---:|']
    if not train.get('selected_actual_counts'):
        lines[2:2]=['**추가 학습 checkpoint가 선택 기준을 넘지 못해 초기값을 유지했다. 규모 확대를 성능 개선으로 보고하지 않는다.**','']
    else:
        a=ev['round3']['splits']['old_heldout']['recall']['all']['@1']
        b=ev['round4b']['splits']['old_heldout']['recall']['all']['@1']
        lines[2:2]=[f'기존 HELD_OUT 회상 @1: round3 {percent(a)}% → round4b {percent(b)}% ({100*(b-a):+.1f}%p).','']
    for k,n in sorted(candidates['unit_counts'].items()):
        lines.append(f'| {k} | {n} |')
    totals={lang:sum(n for k,n in candidates['unit_counts'].items() if k.endswith('/'+lang)) for lang in LANGS}
    lines += ['','| 언어 | 목표 단위 | 실제 새 단위 |','|---|---:|---:|']
    for lang,target in zip(LANGS,(10000,7500,2500)):
        lines.append(f'| {lang} | {target} | {totals[lang]} |')
    if totals[LANGS[2]]<2500:
        lines += ['','**한국어+영어 기술용어 2,500단위 목표는 미달했다.** 한국어 자료에 영어가 실제 등장한 경우만 혼용으로 집계했다. '
                  '한국어에 붙은 조사 때문에 ASCII 기술용어를 놓치지 않도록 경계 검사도 수정했다. 일반 한국어를 임의로 혼용으로 분류하지 않았다.']
    lines += ['','목표는 EN 10,000 / KO 7,500 / KO+EN 기술용어 2,500 단위다. 한국어 사용자 발화를 확인하고 전체 사용자·응답 교환의 실제 영어 기술용어·파일명으로 혼용 여부를 판정했으며 '
              '목표 비율을 맞추려고 번역하거나 한국어를 혼용어로 다시 라벨링하지 않았다. 코딩 궤적과 round3 재생은 합성으로 '
              '집계하고, 저장 노출의 합계 30% 이하를 매 checkpoint까지 지켰다. 실제 후보별 노출 분포는 train.json과 '
              'sampling-preflight.json에 있다.','',
              '| 출처 / 관계 | 후보 n | 감사 n | 일치율 % | 채택 | 방식 |','|---|---:|---:|---:|---|---|']
    for source in sorted({k.split('/')[0] for k in audit['cells']}):
        for relation in (*LABELS,'recall'):
            k=source+'/'+relation
            v=audit['cells'].get(k)
            if v:
                lines.append(f"| {k} | {v['n']} | {v['sample_n']} | {percent(v['agreement'])} | {'채택' if v['retained'] else '제외'} | {v['audit_kind']} |")
            else:
                lines.append(f'| {k} | 0 | 0 | — | 지원 없음 | — |')
    lines += ['',f"Codex 시작 호출: {audit['calls'].get('started',0)} / 300회. 최종 저장 {audit['kept_save']:,}쌍, 회상 {audit['kept_recall']:,}문항.",'',
        f"round3 합성 train 재생은 별도 표본 감사를 거쳐 저장 {replay['kept_save']:,}쌍·회상 {replay['kept_recall']:,}문항을 채택했다. "
        '새 입력 준비 규칙으로 재준비했으며 탈락 관계와 감사에서 개별 오류·입력 부족으로 확인된 행은 재생하지 않았다. '
        '기존 평가 분할은 재생에 포함하지 않았다.','',
        'Taskmaster의 초기 슬롯 변경 규칙은 train 12쌍 사전 감사에서 8쌍만 일치해 폐기했다. 질문형 대안 탐색·철자/단복수·'
        '동일 숫자 표기·잘린 annotation을 보수적으로 제외한 뒤 새 독립 표본으로 최종 감사를 수행했다. 이전 감사의 정정 라벨을 '
        '학습 정답으로 사용하지 않았다. 규칙 변경과 제외 수는 rule-refinement.json에 공개했다.','',
        'WildChat 76개 shard를 구조 필터로 검색해 원문 혼용 후보 3,003단위를 찾고 2,405단위를 추가했다. 선택·평가 '
        '분할과 코딩 자료, 채택된 비-unrelated 쌍과 회상 후보를 보존하면서 사용되지 않는 영어 918·일반 한국어 2,622단위를 '
        '덜어 최종 언어 할당을 맞췄다. 원래 IP bucket까지 추적한 분할 충돌은 0개이며 애매한 연결 네 쌍은 제외했다. '
        'native-mixed-integration.json·wildchat-scale.json·raw-ip-lineage-check.json에 집계와 해시를 보존했다.','',
        'AI Hub는 실제 turn-summary annotation의 존재와 길이를 별도로 검사했다. 7,451단위 중 3,497단위에서 명시적 '
        '사실 요약 근거를 찾았으며 해당 근거가 없는 unrelated 3,030쌍을 버렸다. 요약 원문은 공개하지 않고 해시만 기록했다. '
        '이 검사는 로컬 자기 일관성 검사이며 사람의 의미 판정과 동일하지 않다.','',
        '### 이전 규칙에서 감사에 탈락한 조합','',
        '아래 조합의 기존 후보는 최종 후보에서 제외했다. 코딩 회상은 일반 질문 대신 실제 AST 변경 심볼을 식별하는 별도 '
        '규칙으로 새 질문을 만들었고, WildChat unrelated는 원문 혼용 기술 작업과 원래 IP lineage를 확인하는 더 엄격한 '
        '규칙으로 새 후보를 만들었다. 두 교체 규칙도 별도 고정 표본 감사를 통과해야 채택했다. 잘못된 감사 v1은 여기에 '
        '포함하지 않았으며, 무효 호출을 포함한 모든 호출은 최종 예산에 합산했다.','',
        '| 출처 / 관계 | 당시 후보 n | 감사 n | 일치율 % | 처리 |','|---|---:|---:|---:|---|']
    for key,value in sorted(rejected.items()):
        lines.append(f"| {key} | {value['n']} | {value['sample_n']} | {percent(value['agreement'])} | 기존 규칙 후보 제외 |")
    lines += ['',
        '## 입력 손실과 조기 종료 수정','',
        '파일럿 준비 코드는 Date·App·Project 뒤의 Files 헤더를 앞 10~20토큰 클립으로 지울 수 있었고, 발화 뒤쪽의 '
        '실제 변경값도 prefix 클립으로 잃었다. 이번 실행은 파일을 먼저 두고 양쪽 화자의 앞·뒤를 보존한다. 코딩 단위는 '
        '실제 도구 호출의 변경 줄과 성공 결과를 결정적으로 추출한 요약이다. 질문·관계 라벨로 입력을 바꾸지 않는다. '
        'regression-checks.json에 이전 파일 경로 손실 재현과 수정 후 보존 검사를 남겼다.','',
        '62토큰 저장 입력에서 파일명 전체가 사라지던 코딩 단위는 4,008개 중 2,436개였다. 긴 경로의 basename을 '
        '먼저 보존하는 헤더로 바꾼 뒤 40개로 줄었다. 실제 이전·이후 코드의 AST 선언을 비교해 1,468단위의 변경 심볼을 '
        '확인했고, 고유한 명시적 심볼과 파일로만 89개 회상 질문을 다시 만들었다. 앞서 감사에 탈락한 일반 코딩 질문은 '
        '복원하지 않았다. 질문과 무관한 준비 규칙으로 입력을 갱신하고 영향받은 감사 ID만 재검사했다.','',
        '파일럿은 0.25 epoch 간격 두 검사만으로 0.5 epoch에 중단됐다. 이번에는 최소 1 epoch를 보장하고 이후 '
        '연속 네 검사 무개선 때 중단하며 최대 3 epoch로 제한했다. round3와 원본 base를 모두 head-only·top3 저학습률·'
        '전체 미세조정(round3 LR 2e-5)에 넣은 여섯 후보를 비교했다. 2스레드·batch 4·BelowNormal을 유지했다.','']
    lines += ['head-only 후보의 선택 검사는 고정 encoder의 CLS 특징만 캐시한다. 원래 전체 모델과 classifier의 첫 batch '
              'logit 일치 검사를 거쳤으며 학습되는 head는 매번 다시 계산한다. 같은 초기값의 baseline 선택 점수는 전체 '
              'classifier 지문과 원본 가중치 해시 일치를 확인한 뒤 재사용했다. training-resource.json은 실제 스레드·우선순위·'
              'batch·RAM 표본을 담는다.','']
    lines += ['## 선택 dev 지원과 실제 학습 노출','',
              '전체 새 단위 수와 optimizer가 실제로 읽은 행 수는 다르다. 희소 관계의 고유 행당 반복 12회·합성 노출 30% '
              '상한을 지키는 최대 균형 epoch를 구성했다. 부족한 실제 관계를 허용된 합성 재생으로 보완하되 지원 없는 '
              '출처×관계는 만들지 않았다. 후보별 노출·고유 행 수를 아래에 구별했다.','',
              '| 초기값 / 조건 | 초기 선택 % | 최선 선택 % | 마지막 epoch | 총 행 노출 | 고유 학습 행 | 합성 저장 % |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key,state in train['candidates'].items():
        checks=state['checks']
        best=max([state['initial_dev']['selection_score']]+[c['dev']['selection_score'] for c in checks])
        counts=state['actual_counts']
        save_n=sum(n for k,n in counts.items() if k.startswith('save/'))
        syn=sum(n for k,n in counts.items() if k.startswith('save/') and k.split('/')[1] in ('coding','round3_synthetic'))
        lines.append(f"| {key} | {percent(state['initial_dev']['selection_score'])} | {percent(best)} | {checks[-1]['epoch_fraction']:.2f} | {sum(counts.values())} | {state.get('unique_training_rows',0)} | {percent(syn/save_n if save_n else None)} |")
    selection_rows=[p for p in rows(PRIVATE/'save.jsonl') if p['split']=='selection_dev']
    lines += ['','| 선택 dev 언어 | newer_value n | same_task n | throwaway n | unrelated n |','|---|---:|---:|---:|---:|']
    for lang in LANGS:
        counts=Counter(p['label'] for p in selection_rows if p['language']==lang)
        lines.append('| '+lang+' | '+' | '.join(str(counts[label]) for label in LABELS)+' |')
    lines += ['','**지원 정답이 없는 관계는 선택 dev에서 검증하지 못했다.** 선택 점수의 macro-F1은 지원 관계만의 평균이며 '
              '네 관계 전체의 영어·한국어 독립 검증이 아니다. raw 코퍼스 규모와 목표 달성·출시 검증을 동일시하지 않는다.','',
              'Taskmaster와 WildChat의 실제 newer_value 셀은 감사에서 탈락해 실제 대화의 값 변경에 대한 학습·선택 지원이 '
              '부족하다. 남은 newer_value는 에이전트 코딩과 기존 합성 train에서 온다. 특히 선택 dev의 영어 저장 지원은 '
              '채택된 OASST 관계에 한정된다. 따라서 전체 관계의 언어 간 일반화를 입증한 결과로 읽을 수 없다.','',
              '파일럿 재사용 데이터의 감사에서 질문을 정답처럼 전달한 오류와 원본 구조 근거 누락을 수정했다. 잘못된 감사는 '
              '사용하지 않고 같은 고정 표본을 올바른 전체 교환·원본 근거로 재감사했다. 모든 재호출은 300회 예산에 포함했다. '
              '감사 방법 수정은 audit-method-fix.json, 원래 split 경로 수정은 split-path-fix.json에 보존했다.','']
    lines += ['초기값·자료·입력 표현이 함께 달라진 단일 seed 비교다. 각각의 인과 효과를 분리한 실험은 아니며, '
              '배포나 실제 앱 적용은 수행하지 않았다.','']
    def tables(title,splits):
        languages=['all',*LANGS]
        languages += sorted({k for s in splits for k in ev['round4b']['splits'][s]['save'] if k.startswith('source:')})
        lines.extend(['## '+title,'','| 분할 | 언어 | 지표 | 분모 | round2 % | round3 % | round4b % |',
                      '|---|---|---|---:|---:|---:|---:|'])
        for split in splits:
            for lang in languages:
                for job,metric,label in [('recall','@1','회상 @1'),('recall','@3','회상 @3'),('recall','@5','회상 @5'),('save','accuracy','저장 4분류')]:
                    values=[ev[n]['splits'][split][job].get(lang,{}) for n in names]
                    count=values[-1].get('n',0)
                    if count or (split.endswith('_heldout') and lang in ('all',*LANGS)):
                        lines.append(f'| {split} | {lang} | {label} | {count} | '+' | '.join(percent(v.get(metric)) for v in values)+' |')
        lines.extend(['','| 분할 | 언어 | 모델 | 학습 다수 % | 분할 다수 % | 입력 정보 손실 회상 n | 입력 정보 손실 저장 n |',
                      '|---|---|---|---:|---:|---:|---:|'])
        for split in splits:
            for lang in languages:
                for n in names:
                    result=ev[n]['splits'][split]
                    sv,rm=result['save'].get(lang,{}),result['recall'].get(lang,{})
                    if sv or rm:
                        lines.append(f"| {split} | {lang} | {n} | {percent(sv.get('majority_baseline'))} | {percent(sv.get('oracle_split_majority'))} | {rm.get('input_insufficient_n',0)} | {sv.get('input_insufficient_n',0)} |")
        for metric,title in [('accuracy','관계별 재현율'),('one_vs_rest_accuracy','관계별 일대나머지 이진 정확도')]:
            lines.extend(['','### '+title,'','| 분할 | 언어 | 관계 | 정답 n | 이진 다수 % | round2 % | round3 % | round4b % |',
                          '|---|---|---|---:|---:|---:|---:|---:|'])
            for split in splits:
                for lang in languages:
                    values=[ev[n]['splits'][split]['save'].get(lang,{}) for n in names]
                    if not values[-1]:
                        continue
                    for relation in LABELS:
                        entries=[v.get('per_relation',{}).get(relation,{}) for v in values]
                        lines.append(f"| {split} | {lang} | {relation} | {entries[-1].get('n',0)} | {percent(entries[-1].get('binary_majority_baseline'))} | "+' | '.join(percent(e.get(metric)) for e in entries)+' |')
        lines.extend(['','관계 정답이 0이면 재현율은 —이며 해당 이진 정확도는 음성 오탐만 반영한다. 분모·혼동행렬은 report.json에 있다.',''])
    tables('1단계: 기존 학습 기록',('train',))
    tables('2단계: 기존 합성 dev / test',('dev','test'))
    tables('3단계: 미학습 도메인 / HELD_OUT / 평가 전용 저장 probe',('unseen','old_heldout','probe'))
    tables('새 실제 출처 held-out 및 독립 선택 dev',('selection_dev','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout'))
    lines += ['## 속도와 상주 RAM','','| 모델 | 언어 | TOP10 중앙값 s | p95 s | 상주 증가 MB | 전체 상주 최대 MB |','|---|---|---:|---:|---:|---:|']
    for n,s in speed.items():
        for lang,v in s['recall'].items():
            lines.append(f"| {n} | {lang} | {v['median_seconds']:.3f} | {v['p95_seconds']:.3f} | {s['resident_delta_peak_bytes']/1e6:.1f} | {s['resident_peak_bytes']/1e6:.1f} |")
    lines += ['','round3와 같은 별도 프로세스·SentencePiece·batch1 경로다. 회상 2스레드, 저장 1스레드, '
              '동일 대기 비율을 사용하며 모델 로드 시간은 지연에서 제외한다. 전체 상주는 Python/ORT를 포함한다.','']
    for n,s in speed.items():
        lines.append(f"- {n}: 저장 중앙값 {s['save']['median_seconds']:.3f}s, p95 {s['save']['p95_seconds']:.3f}s; int8 {s['weights_bytes']/1e6:.1f}MB.")
    host=speed['round4b'].get('host_load_observations',{})
    if host:
        lines += ['',f"round4b 측정 직전/직후 호스트 CPU 사용률은 {host['before']['cpu_percent']:.1f}% / "
            f"{host['after']['cpu_percent']:.1f}%, 가용 RAM은 {host['before']['ram_available_bytes']/1e9:.2f}GB / "
            f"{host['after']['ram_available_bytes']/1e9:.2f}GB였다. 기존 두 모델은 이전 측정값이므로 동일 시스템 부하를 "
            '통제한 재측정 비교는 아니다.','']
    lines += ['','## 로컬 내보내기','',
        f"- int8 ONNX: `{export['model_path']}` ({export['model_bytes']/1e6:.1f}MB), SHA-256 `{export['model_sha256']}`.",
        f"- SentencePiece: `{export['sentencepiece_path']}`, SHA-256 `{export['sentencepiece_sha256']}`.",
        '- 입력 상한 128토큰, 출력 순서는 `recall_relevant, newer_value, same_task, throwaway, unrelated`다. '
        '현재 준비 코드와 export.json의 준비 규칙·manifest 해시를 함께 사용해야 한다. 원래 앱에 연결하지 않았다.','',
        '| 변환 | 선택 dev 네 입력의 최대 logit 차이 | 저장 argmax 일치 |','|---|---:|---|']
    for key,value in export['parity'].items():
        lines.append(f"| {key} | {value['max_abs_logits_difference']:.6g} | {value['save_argmax_equal']} |")
    lines += ['','FP32 ONNX는 PyTorch와 허용 오차 안에서 일치함을 확인했다. 위 네 입력의 정밀도 검사는 전체 정확도 '
              '검사를 대신하지 않으며, 앞선 성능 표는 실제 int8 모델로 측정했다.','']
    lines += ['','## 출처와 보존 범위','',
              '- [Taskmaster-1 공식 저작권 고지](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/README.md): Google Research, CC BY 4.0. 슬롯 구조 선별·질문 템플릿 추가.',
              '- [SWE-rebench-OpenHands-Trajectories 공식 카드](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/blob/35455389ab51bf5e2306bfd436ef72d0f98bf882/README.md): Nebius, CC BY 4.0. 에이전트 생성. 저장소 전체 분리.',
              '- [WildChat-4.8M 공식 라이선스](https://huggingface.co/datasets/allenai/WildChat-4.8M/blob/c827c6df8fcf008219ffaffa4d1dd77491099367/LICENSE.md): AllenAI, ODC-BY 1.0. IP hash는 보수적 분할 묶음이며 동일인 증거가 아니다.',
              '- AI Hub 71678·71674: 사용자 승인 로컬 자료, 라벨링 JSON만 추출. episode 전체 held-out, Validation의 선택 주제 전체를 train에서 제외.',
              '- OASST 영어는 선택 dev만, round3 합성은 기존 train만 재생. 제외 벤치마크 및 그 파생 자료의 수집·학습·선택 사용은 0개.',
              '', '가중치·원문·파생 문장·SentencePiece는 로컬 연구 산출물이며 git에 포함하지 않았다. 스크립트·ID·해시·집계만 커밋했고 push/tag/release/upload는 하지 않았다.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'design-note.md').write_text('## 2026-11-10 round4b 연구 메모\n\n'+
        f"구조 라벨의 출처별 감사 후 `{train['selected_epoch']}`를 선택했다. 새 EN/KO 선택 dev 점수 {percent(train['best_dev_score'])}%. "+
        'AI Hub 원문 외부 전송 0개, 코딩+합성 재생 저장 노출 30% 이하, 여섯 후보 실제 학습을 확인했다. '+
        '기존 세 단계 표와 신규 출처 held-out, 속도·RAM은 research/runs/librarian-round4b-20261110/README.md를 참조한다. '+
        '연구 폴더 한정 작업 지시에 따라 이 메모를 docs/design/librarian.md에 반영할 전달본으로 남겼다.\n',encoding='utf-8')


from librarian_round4b_report_v5 import report

if __name__=='__main__':
    report()
