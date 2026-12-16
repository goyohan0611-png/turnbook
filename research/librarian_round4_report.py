"""Korean round4 report, three unchanged prior tiers plus source-group heldout.

Never commit raw or derived conversational text, tokenizer assets or weights.
"""
from __future__ import annotations

from collections import Counter
import json

from librarian_round4_data import HERE, ROOT, OUT, write, digest
from librarian_round4_labels import read, rows

PRIOR = HERE/'runs/librarian-units-round3-20261109'
LANGUAGES = ('all', 'English', 'Korean', 'Korean with English technical terms')
RELATIONS = ('newer_value','same_task','throwaway','unrelated')


def percent(value):
    return '—' if value is None else f'{100*value:.1f}'


def report():
    evaluations={name:read(OUT/f'evaluation-{name}.json') for name in ('round2','round3','round4')}
    assert all(r['complete'] for r in evaluations.values())
    train,manifest,export=(read(OUT/f'{name}.json') for name in ('train','manifest','export'))
    speeds={name:read((OUT if name=='round4' else PRIOR)/f'speed-{name}.json')
            for name in ('round2','round3','round4')}
    calls=rows(OUT/'calls.jsonl')
    usage=Counter()
    for call in calls:
        usage.update(call.get('usage',{}))
    evidence={'evaluations':evaluations,'train':train,'manifest':manifest,'export':export,
              'speeds':speeds,'calls':dict(Counter(c['status'] for c in calls)),
              'tokens':dict(usage),'protocol_sha256':digest(OUT/'protocol.json'),
              'sources_sha256':digest(OUT/'sources.json'),'published':False}
    write(OUT/'report.json',evidence)
    lines=['# 사서 round 4: 실제 사용자 대화 혼합 실험','',
        '실제 WildChat 사용자 입력을 추가하고, round 3의 교환 단위·128토큰 준비 입력·5출력·TOP10 평가를 유지했다. '
        'Chronicles와 한국어 공감 자료의 GPT 생성 부분은 합성 보조 출처로 표시했다. '
        'IP 해시 그룹은 동일 인물을 보증하지 않으며, 여러 대화가 관측된 IP 묶음을 보수적으로 같은 분할에 둔 것이다.','',
        '모델 선택은 **새 OpenAssistant/oasst2 dev만** 사용했다. 기존 dev/test/unseen/old_heldout/probe와 '
        '신규 real_heldout은 초기값·학습률·epoch 선택에서 제외했다. 정답 오류는 독립 감사 불일치로 제외하고 '
        '128토큰 판별 정보 손실은 train에서만 제외했으며, 선택·시험에서는 분모와 손실 수를 함께 유지했다.','',
        f"초기값: `{train['selected_initialization']}`. 최종 체크포인트: `{train['selected_epoch']}`. "
        f"새 dev 선택 점수: {percent(train['best_dev_score'])}%. 최대 2 epoch, batch 4, CPU 2스레드, "
        'BelowNormal이며, 전체 동결·낮은 head LR, 하위 9층 동결·낮은 LR, 전체 동결·기존 head LR의 '
        '세 조건과 조기 종료는 모델 선택 전에 protocol.json에 고정했다.','',
        '기존 round2·round3 표의 값은 이전 실행의 원래 분모와 임계값을 그대로 보존했다. '
        'round4도 동일한 이전 입력을 평가한다. 과거 학습 분할 점수는 암기 진단이며, '
        '회상 @k는 정답이 이미 포함된 10개 후보 내 순위 정확도다. 실제 검색기 후보 회수율이나 최종 답변 정확도는 아니다.','']
    if not train.get('selected_actual_counts'):
        lines[2:2]=['**결론: 성능 개선 목표를 달성하지 못했다. 새 dev의 사전 기준에 따라 추가 학습 전 round3 모델을 유지했다.**','']
    r3=evaluations['round3']['splits']
    r4=evaluations['round4']['splits']
    old1=r4['old_heldout']['recall']['all']['@1']
    old3=r3['old_heldout']['recall']['all']['@1']
    lines += [f"기존 HELD_OUT 회상 @1은 round3 {percent(old3)}% → round4 {percent(old1)}% "
              f"({100*(old1-old3):+.1f}%p)였다. 저장 4분류는 old_heldout "
              f"{percent(r3['old_heldout']['save']['all']['accuracy'])}% → "
              f"{percent(r4['old_heldout']['save']['all']['accuracy'])}%, probe "
              f"{percent(r3['probe']['save']['all']['accuracy'])}% → "
              f"{percent(r4['probe']['save']['all']['accuracy'])}%였다.", '',
              '단일 연구 실행이며 데이터 효과와 warm-start 효과의 인과 분해나 한국어 출시 검증을 완료했다는 뜻은 아니다. '
              '새 독립 한국어 dev와 혼용어 held-out의 수급 부족은 실제 분모로 표시한다.','']
    if evaluations['round4'].get('prior_split_reuse'):
        lines += ['round4의 기존 여섯 분할은 int8 바이트·부동소수점 텐서·SentencePiece·준비 입력 '
            '·평가 코드·런타임 버전이 모두 round3와 같음을 확인한 뒤 이전 측정을 재사용했다. '
            '중복 실행을 중단한 기록과 해시 증거는 evaluation-reuse-proof.json에 있다. '
            '새 실제 대화 분할은 이번 실행에서 별도로 추론했다.','']
    if evaluations['round3'].get('identical_model_new_split_reuse'):
        lines += ['round3와 선택된 round4는 같은 int8 파일이므로 새 분할의 네이티브 5출력 추론 측정도 공유했다. '
            '두 열의 같은 수치는 별도 모델의 독립 개선이 아니라 동일 모델의 결과다.','']
    schema=read(OUT/'schema.json')
    wild=[v for k,v in schema.items() if k.startswith('wildchat-')]
    wild_n=sum(v['rows'] for v in wild)
    ko_n=sum(v.get('language',{}).get('Korean',0) for v in wild)
    lines += ['## 확보량과 실제 학습 노출','',
        f'선택한 WildChat {len(wild)}개 shard의 {wild_n:,}대화 중 주언어 Korean 표시는 {ko_n:,}개 '
        f'({100*ko_n/wild_n:.3f}%)였다. 이 선택 표본을 전체 데이터의 한국어 비율로 일반화하지 않는다. '
        '원문 사용자 발화의 한글 신호는 language-evidence.json에 별도 기록했다. '
        '한국어 혼용은 교환 전체의 기술 영어 포함 여부이며, 영어 사용자 입력을 한국어 모델 답변만으로 대체하지 않았다.','',
        '중요한 수급 한계가 있다. 실제 대화의 train에서 감사·입력 검증을 모두 통과한 newer_value는 1쌍이고, '
        'OASST 선택 dev에는 newer_value 정답이 없다. 따라서 dev의 macro-F1은 지원되는 세 관계의 평균이며 '
        '네 관계 전체의 독립 검증이 아니다. 한국어 공감 보조 자료는 감사 후 유효 저장 쌍이 남지 않아 학습 노출이 0이었다. '
        '이 미달을 합성 정정이나 임의 라벨로 채우지 않았다.','',
        '실제 원문에서 정정·짧은 인사/감사 후보를 더 찾았으나 라벨은 강제하지 않았다. '
        '추가 후보는 train에만 넣었고, 독립 선택 dev 확장은 OASST 원문 경로에만 한정했다. '
        '모든 수집 변경은 모델을 불러오기 전에 고정했으며, 기존 old_heldout/probe의 사례나 점수로 후보를 만들지 않았다.','',
        '| 작업 | 출처 | 언어 | 선택 체크포인트까지 추가 학습 노출 |',
        '|---|---|---|---:|']
    exposures=Counter()
    for key,n in train.get('selected_actual_counts',{}).items():
        task,source,lang,target=key.split('/')
        exposures[(task,source,lang)]+=n
    for (task,source,lang),n in sorted(exposures.items()):
        lines.append(f'| {task} | {source} | {lang} | {n} |')
    if not exposures:
        lines += ['| 전체 | 추가 학습 전 초기값 | — | 0 |','',
                  '새 dev에서 추가 학습 체크포인트가 사전 개선 기준을 넘지 못해 초기값을 최종 선택했다. '
                  'selected-weight-identity.json에서 선택된 201개 부동소수점 텐서가 round3와 완전히 같음을 확인했다. '
                  '따라서 이 실행을 실제 대화 추가 학습의 성능 개선으로 해석할 수 없다.']
    lines += ['', '## 새 dev 선택 경과','',
        '선택 점수는 회상 @1과 지원 관계 macro-F1의 평균이다. 현재 최선보다 0.002를 넘게 개선해야 '
        '교체하고, 0.25 epoch 간격의 두 검사에서 그 개선이 없으면 중단했다. '
        '이 기준은 기존 평가 분할을 다시 실행하기 전에 고정했다. '
        '세 조건 모두 첫 epoch의 62/124 step, 즉 0.5 epoch에서 조기 종료됐다. '
        '이 실행만으로 더 긴 학습에서도 개선이 없다고 결론 내리지는 않는다.','',
        '| 조건 | 체크포인트 | 선택 점수 % | 저장 macro-F1 % | 회상 @1 % |',
        '|---|---|---:|---:|---:|']
    for name,value in train['initializations'].items():
        lines.append(f"| {name} | initial | {percent(value['selection_score'])} | "
            f"{percent(value['macro_f1'])} | {percent(value['recall'].get('all',{}).get('@1'))} |")
    for name,state in train['candidates'].items():
        for check in state['checks']:
            value=check['dev']
            lines.append(f"| {name} | {check['checkpoint']} | {percent(value['selection_score'])} | "
                f"{percent(value['macro_f1'])} | {percent(value['recall'].get('all',{}).get('@1'))} |")
    lines += ['', '각 후보의 전체 실제 노출은 train.json, 두 epoch의 계획 분포는 sampling-preflight.json에 있다. '
        '저장은 매 평가 지점까지 합성 보조와 기존 합성 재생을 합쳐 20% 이하로 제한했다. '
        '각 실제 저장 쌍/단위 반복에는 상한을 두었으며, 출처×언어×관계에 원문 지원이 없는 조합을 생성하지 않았다. '
        '따라서 모든 조합의 완전한 균형이나 충분한 한국어 4관계 검증을 주장하지 않는다.','']
    def tables(title,splits):
        languages=list(LANGUAGES)
        languages+=sorted({k for split in splits for k in
            evaluations['round4']['splits'][split]['save'] if k.startswith('source:')})
        lines.extend(['## '+title,'',
            '| 분할 | 언어 | 지표 | 분모 | round2 % | round3 % | round4 % |',
            '|---|---|---|---:|---:|---:|---:|'])
        for split in splits:
            for lang in languages:
                for job,metric,label in [('recall','@1','회상 @1'),('recall','@3','회상 @3'),
                                         ('recall','@5','회상 @5'),('save','accuracy','저장 4분류')]:
                    values=[evaluations[name]['splits'][split][job].get(lang,{}) for name in evaluations]
                    n=values[-1].get('n',0)
                    if n or (split in ('selection_dev','real_heldout') and lang in LANGUAGES):
                        lines.append(f'| {split} | {lang} | {label} | {n} | '+
                                     ' | '.join(percent(v.get(metric)) for v in values)+' |')
        lines.extend(['','| 분할 | 언어 | 모델 | 학습 다수 % | 분할 다수 % | 입력 정보 손실 회상 n | 입력 정보 손실 저장 n |',
                      '|---|---|---|---:|---:|---:|---:|'])
        for split in splits:
            for lang in languages:
                for name in evaluations:
                    result=evaluations[name]['splits'][split]
                    sv,rm=result['save'].get(lang,{}),result['recall'].get(lang,{})
                    if sv or rm:
                        lines.append(f"| {split} | {lang} | {name} | {percent(sv.get('majority_baseline'))} | "
                            f"{percent(sv.get('oracle_split_majority'))} | {rm.get('input_insufficient_n',0)} | "
                            f"{sv.get('input_insufficient_n',0)} |")
        for metric,title in [('accuracy','관계별 재현율'),('one_vs_rest_accuracy','관계별 일대나머지 이진 정확도')]:
            lines.extend(['','### '+title,'',
                '| 분할 | 언어 | 관계 | 정답 n | 이진 다수 % | round2 % | round3 % | round4 % |',
                '|---|---|---|---:|---:|---:|---:|---:|'])
            for split in splits:
                for lang in languages:
                    values=[evaluations[name]['splits'][split]['save'].get(lang,{}) for name in evaluations]
                    if not values[-1]:
                        continue
                    for relation in RELATIONS:
                        entries=[v.get('per_relation',{}).get(relation,{}) for v in values]
                        lines.append(f"| {split} | {lang} | {relation} | {entries[-1].get('n',0)} | "
                            f"{percent(entries[-1].get('binary_majority_baseline'))} | "+
                            ' | '.join(percent(e.get(metric)) for e in entries)+' |')
        lines.extend(['','정답 수 0인 관계의 재현율은 측정할 수 없다. 해당 이진 정확도는 음성의 오탐만 반영한다. '
                      '전체 혼동행렬·관계별 분모·도메인별 수치는 report.json에 보존했다.',''])
    for title,splits in [('1단계: 기존 학습 기록',('train',)),
                         ('2단계: 기존 합성 dev / test',('dev','test')),
                         ('3단계: 미학습 도메인 / HELD_OUT / 평가 전용 저장 probe',('unseen','old_heldout','probe')),
                         ('4단계: 새 실제 대화와 합성 보조 출처',('real_train','selection_dev','real_heldout'))]:
        tables(title,splits)
    lines.extend(['## 출처 분리와 새 held-out의 해석','',
        'WildChat은 IP 해시 그룹 전체, Chronicles는 episode 전체를 분할했다. 정확히 중복된 교환이 '
        '발견된 선택 그룹은 같은 연결요소로 묶어 분할했고, 별도 사용자 간 unrelated 후보는 train 안에서만 만들었다. '
        'Chronicles는 LLM 생성 대화이므로 실제 사람 held-out과 같은 의미로 해석하지 않는다. '
        'OpenAssistant 한국어 수급은 매우 적어 영어 선택 점수와 함께 한국어 출시 준비 완료를 주장하지 않는다. '
        'EN/KO 혼합 목표와 실제 감사 통과량·노출량은 구별한다.','',
        '## 속도와 상주 RAM','',
        '| 모델 | 언어 | TOP10 중앙값 s | p95 s | 상주 증가 MB | 전체 상주 최대 MB |',
        '|---|---|---:|---:|---:|---:|'])
    for name,speed in speeds.items():
        for lang,value in speed['recall'].items():
            lines.append(f"| {name} | {lang} | {value['median_seconds']:.3f} | {value['p95_seconds']:.3f} | "
                f"{speed['resident_delta_peak_bytes']/1e6:.1f} | {speed['resident_peak_bytes']/1e6:.1f} |")
    lines.extend(['','round3와 동일한 별도 프로세스·SentencePiece·batch1 측정이다. 회상은 2스레드, 저장은 1스레드이고 '
        '저장 쌍 사이 휴식으로 0.36 core를 목표로 했다. 모델 로드 시간과 단위 생성은 지연에서 제외한다. '
        'Python/ORT를 포함한 전체 상주와 로드 전 대비 증가량이며, 제품 배포 코어의 RAM과 같다는 주장은 아니다. '
        'round3/4 모델 파일은 동일하므로 두 측정의 속도·상주 차이를 모델 최적화 효과로 해석하지 않는다.',''])
    for name,speed in speeds.items():
        lines.append(f"- {name}: 저장 4분류 중앙값 {speed['save']['median_seconds']:.3f}s, "
            f"p95 {speed['save']['p95_seconds']:.3f}s; int8 {speed['weights_bytes']/1e6:.1f}MB; "
            f"대기 CPU {speed['idle_core_fraction']:.4f} core.")
    lines.extend(['','## 로컬 산출물과 호출 장부','',
        f"- int8 경로: `{export['model_path']}`",
        f"- SentencePiece 경로: `{export['sentencepiece_path']}`",
        f"- Codex 실제 시작 {sum(c['status']=='started' for c in calls)}/500회, "
        f"성공 {sum(c['status']=='ok' for c in calls)}회, 실패 {sum(c['status']=='failed' for c in calls)}회, "
        f"timeout {sum(c['status']=='timeout' for c in calls)}회.",
        '- 제공된 성공 호출 토큰: `'+json.dumps(dict(usage),ensure_ascii=False)+'`.',
        '- 실패 호출의 원격 토큰과 금액은 제공되지 않으므로 추정하지 않았다.','',
        '원문·원문을 포함한 파생 학습/질문/감사 파일과 가중치는 raw/, private/, weights/ 아래 로컬 보관하며 git에서 제외한다. '
        '커밋 대상은 스크립트·출처/선택/라벨 ID와 해시 manifest·집계 보고서뿐이다. '
        'push/tag/release/upload는 수행하지 않았고 실제 사용자 메모리나 앱 폴더에 접근하지 않았다.','',
        '현재 로컬 자료와 가중치를 유지한 환경의 재개 순서:','',
        '```powershell',
        'python research/librarian_round4_labels.py annotate_batch --batch-size 4',
        'python research/librarian_round4_qa.py',
        'python research/librarian_round4_labels.py assemble',
        'python research/librarian_round4_check.py integrity',
        'python research/librarian_round4_check.py verify_source_units',
        'python research/librarian_round4_check.py training_preflight',
        'python research/librarian_round4_fit.py train',
        'python research/librarian_round4_fit.py export',
        'python research/librarian_round4_fit.py evaluate --model round2',
        'python research/librarian_round4_fit.py evaluate --model round3',
        'python research/librarian_round4_fit.py evaluate --model round4',
        'python research/librarian_round4_fit.py speed',
        'python research/librarian_round4_report.py',
        '```','',
        '원문·파생 질문·가중치가 없는 새 체크아웃은 기존 baseline 로컬 가중치와 pinned source를 별도로 준비하고 '
        '새 라벨링 실행으로 시작해야 한다. ID/해시만으로 비공개 질문 텍스트나 가중치를 복원할 수 있다는 뜻은 아니다.','',
        '## NOTICE','',
        '- **WildChat-4.8M**, Allen Institute for AI 및 기여자: '
        '[원출처](https://huggingface.co/datasets/allenai/WildChat-4.8M), '
        '[ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). '
        '독성·민감정보·도메인 필터, ID 그룹화, 교환 추출 및 파생 라벨링을 적용했다. '
        '데이터베이스 라이선스가 개별 콘텐츠 권리나 OpenAI 출력 조건까지 일괄 정리한다는 뜻은 아니다.',
        '- **Conversation Chronicles**, Jihyoung 및 원 연구 저자/기여자: '
        '[원출처](https://huggingface.co/datasets/jihyoung/ConversationChronicles), '
        '[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). '
        'LLM 생성 원문에 세션/화자 보존, 필터 및 파생 라벨링을 적용했다.',
        '- **OpenAssistant/oasst2**, LAION/OpenAssistant 기여자: '
        '[원출처](https://huggingface.co/datasets/OpenAssistant/oasst2), '
        '[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). '
        '승인·비삭제·비합성 메시지의 단일 root-to-leaf 경로를 추출해 선택 dev로만 사용했다.',
        '- **empathetic_dialogues_ko**, Smoked-Salmon-s 및 원 기여자: '
        '[원출처](https://huggingface.co/datasets/Smoked-Salmon-s/empathetic_dialogues_ko), '
        '[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). '
        '원 source 필드의 GPT-3.5/GPT-4 생성 계보를 보존하고 작은 한국어 합성 보조로만 사용했다.',
        '- **mmarco-mMiniLMv2-L12-H384-v1**, cross-encoder 및 MiniLM 기여자: '
        '[원출처](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1). '
        '기존 tokenizer·준비 입력을 유지하고 새 학습 및 int8 양자화를 적용했다.','',
        '각 데이터의 고정 revision·변환 parquet revision·다운로드 URL·파일 해시는 sources.json에 있다. '
        '조사 보고서의 한국어 수급·원문 재배포·OpenAI 출력 조건 한계를 함께 적용하며, 이 로컬 연구 실행을 '
        '외부 출시나 원문/모델 업로드 허가로 해석하지 않는다.',''])
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    note=['# docs/design/librarian.md에 반영할 round4 연구 노트','',
        f"선택 체크포인트 `{train['selected_epoch']}`, 새 OASST2 dev만으로 선택. "
        '기존 세 평가 단계와 신규 그룹 held-out, 언어별 수치 및 호출 비용은 '
        '`research/runs/librarian-round4-20261110/README.md`와 `report.json` 참고.','',
        f"old_heldout @1 {percent(old1)}%, 저장 {percent(r4['old_heldout']['save']['all']['accuracy'])}%; "
        f"probe 저장 {percent(r4['probe']['save']['all']['accuracy'])}%. "
        '선택 모델은 round3와 같은 201개 텐서와 같은 int8 SHA를 갖는다. 실제 train 정정은 1쌍, '
        '선택 dev 정정은 0쌍이며 입력 손실·소량 검증·조기 종료 영향을 이 실행만으로 인과 분해하지 않았다.','',
        '작업 범위가 research/로 제한되어 이 메모를 run 안에 남겼다. coordinator가 설계 문서에 반영할 수 있다.','']
    (OUT/'design-note.md').write_text('\n'.join(note),encoding='utf-8')


if __name__=='__main__':
    report()
