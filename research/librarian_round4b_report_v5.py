"""Korean recovery report, aggregate metrics only; no raw source content."""
from collections import Counter
from librarian_round4b_data import OUT,PRIVATE,PRIOR,LANGS,LABELS,read
from librarian_round4b_extract import write


def pct(v):return '—' if v is None else f'{100*v:.2f}'


def selection_from_aggregates(split):
    """Reconstruct the frozen EN/pooled-KO score from int8 confusion counts."""
    scores={}
    for group,languages in (('English',LANGS[:1]),('Korean',LANGS[1:])):
        matrix={a:{b:0 for b in LABELS} for a in LABELS}
        for language in languages:
            cell=split.get('save',{}).get(language,{})
            for a,row in cell.get('confusion',{}).items():
                for b,n in row.items():matrix[a][b]+=n
        save_n=sum(sum(row.values()) for row in matrix.values())
        parts=[]
        if save_n:
            f1=[]
            for label in LABELS:
                support=sum(matrix[label].values());predicted=sum(row[label] for row in matrix.values())
                f1.append(2*matrix[label][label]/(support+predicted) if support else 0.)
            parts.append(sum(f1)/4)
        recall=[split.get('recall',{}).get(language,{}) for language in languages]
        recall_n=sum(v.get('n',0) for v in recall)
        if recall_n:parts.append(sum(v.get('n',0)*v.get('@1',0) for v in recall)/recall_n)
        scores[group]={'score':sum(parts)/len(parts) if parts else None,'save_n':save_n,'recall_n':recall_n}
    assert all(v['score'] is not None for v in scores.values())
    return {'selection_score':sum(v['score'] for v in scores.values())/2,'groups':scores,
        'used_to_reselect_model':False,'macro_f1_denominator':4}


def report():
    names=('round2','round3','round4b')
    ev={n:read(OUT/f'evaluation-{n}.json') for n in names}
    assert all(v['complete'] for v in ev.values())
    train,manifest,audit,export=[read(OUT/(n+'.json')) for n in ('train','manifest','audit','export')]
    coverage=read(OUT/'relation-coverage.json');mining=read(OUT/'relation-mining.json')
    preflight=read(OUT/'sampling-preflight.json');replay=read(OUT/'replay-audit.json')
    speed={n:read(OUT/f'speed-{n}.json') for n in names}
    settings=read(OUT/'protocol.json')
    thread_map=settings.get('threads_by_initialization',{'round3':2,'original_base':2})
    selected_key='/'.join(train['selected_epoch'].split('/')[:2])
    selected_recipe={'candidate':selected_key,'checkpoint':train['selected_epoch'],
        'config':train['candidates'][selected_key]['config'],
        'threads':train['candidates'][selected_key].get('threads',thread_map[selected_key.split('/')[0]]),
        'batch':4,'effective_batch':4,'selection_score':train['best_dev_score']}
    int8_selection=selection_from_aggregates(ev['round4b']['splits']['selection_dev'])
    polarity=read(OUT/'relatedness-polarity.json') if (OUT/'relatedness-polarity.json').exists() else None
    if polarity:assert polarity['complete']
    quantization=read(OUT/'quantization-check.json') if (OUT/'quantization-check.json').exists() else None
    if quantization:assert quantization['complete']
    test_winners={}
    for task,metric in (('recall','@1'),('save','macro_f1')):
        values={n:ev[n]['splits']['test'].get(task,{}).get('all',{}).get(metric) for n in names}
        available={n:v for n,v in values.items() if v is not None}
        best=max(available.values()) if available else None
        test_winners[task+'/'+metric]={'scores':values,'winners':[n for n,v in available.items() if v==best],
            'scope':'round2, round3, and selection-dev-locked round4b; no TEST-based model selection'}
    assessment={}
    for split in ('test','unseen','old_heldout','probe','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout'):
        assessment[split]={}
        for task,metric in (('recall','@1'),('save','macro_f1')):
            old=ev['round3']['splits'][split].get(task,{}).get('all',{}).get(metric)
            new=ev['round4b']['splits'][split].get(task,{}).get('all',{}).get(metric)
            assessment[split][task+'/'+metric]={'round3':old,'round4b':new,
                'delta_percentage_points':100*(new-old) if old is not None and new is not None else None}
    write(OUT/'report.json',{'complete':True,'evaluations':ev,'train':train,'manifest':manifest,
        'audit':audit,'replay_audit':replay,'relation_coverage':coverage,'relation_mining':mining,
        'export':export,'speed':speed,'protocol':settings,'test_observed_winners':test_winners,'selected_recipe':selected_recipe,
        'int8_selection_revalidation':int8_selection,
        'recall_relatedness_polarity':polarity,
        'quantization_validation':quantization,
        'observed_int8_changes_from_round3':assessment,
        'published':False,'raw_text_in_git':False})
    lines=['# 사서 round4b 복구·희소 관계 채굴 실험','',
        f"최종 선택은 `{train['selected_epoch']}`, 영어·한국어 동등 가중 selection dev 점수는 {pct(train['best_dev_score'])}%다. "
        '세 학습 조건(head_only, top3, full)과 두 초기값(round3, original_base)의 여섯 후보를 모두 실행했다.','']
    config=selected_recipe['config']
    lines += [f"같은 selection dev의 int8 재검증 점수는 {pct(int8_selection['selection_score'])}%입니다 "
        f"(학습 중 FP32 선택 점수 {pct(train['best_dev_score'])}%). "
        '언어 가중치와 한국어 합산·고정 네 관계 F1 규칙을 그대로 재구성했으며, 모델을 다시 선택하지 않았습니다.','']
    if quantization:
        lines += [f"**양자화 검증:** 동일 dev·동일 평가 경로에서 FP32 ONNX 점수는 "
            f"{pct(quantization['fp32_onnx']['selection_score'])}%, int8 ONNX는 "
            f"{pct(quantization['int8_onnx']['selection_score'])}%로 "
            f"{100*quantization['int8_score_delta_from_fp32']:+.2f}pp 차이입니다. "
            '작은 변환 점검 입력의 argmax 일치만으로 전체 dev 성능 보존을 보장할 수 없었습니다. '
            '기존 int8 아티팩트와 평가 결과를 그대로 보존했으며, dev 점수로 재선택하거나 다시 학습하지 않았습니다. '
            '수치·모델 해시·재검증 범위는 quantization-check.json에 기록했습니다.','']
    lines += [f"선택 레시피는 `{selected_key}`: encoder 앞 {config['freeze']}개 층 동결, "
        f"encoder 학습률 {config['encoder_lr']:g}, head 학습률 {config['head_lr']:g}, "
        f"AdamW·weight decay 0.01·batch/유효 batch 4, 학습 {selected_recipe['threads']}스레드·BelowNormal입니다. "
        'round 5의 레시피 참조값이며 TEST 결과로 재선택하지 않았습니다.','']
    test=assessment['test'];old=assessment['old_heldout'];probe=assessment['probe']
    lines += [f"관측 결과: synthetic TEST 저장 macro-F1은 round3 {pct(test['save/macro_f1']['round3'])}% → "
        f"round4b {pct(test['save/macro_f1']['round4b'])}%, 회상 @1은 {pct(test['recall/@1']['round3'])}% → "
        f"{pct(test['recall/@1']['round4b'])}%입니다. old_heldout 저장 macro-F1은 "
        f"{pct(old['save/macro_f1']['round3'])}% → {pct(old['save/macro_f1']['round4b'])}%, probe는 "
        f"{pct(probe['save/macro_f1']['round3'])}% → {pct(probe['save/macro_f1']['round4b'])}%입니다. "
        '모든 분할에서 함께 상승한 결과는 아닙니다.','',
        '새 실제 held-out의 지원 관계 macro-F1 (round3 → round4b): '+
        '; '.join(f"{source} {pct(assessment[source+'_heldout']['save/macro_f1']['round3'])}% → "
                  f"{pct(assessment[source+'_heldout']['save/macro_f1']['round4b'])}%"
                  for source in ('wildchat','aihub','taskmaster','coding'))+'. '
        '출처마다 존재하는 관계와 분모가 다르므로 관계별·언어별 지지량을 함께 해석해야 합니다.','',
        '비교는 각 모델의 int8 결과입니다. FP32 전체 벤치마크를 별도로 평가하지 않았으므로 관측 차이를 학습 효과와 양자화 효과로 분해하지 않습니다.','']
    resumes=[e for e in train.get('resume_events',[]) if not e.get('completed_candidate_boundary_only')]
    if resumes:
        lines+=['앱 재시작으로 중단된 학습은 마지막 원자적 체크포인트의 모델·optimizer·RNG·누적 노출·로그를 함께 복원했습니다. '
            '완료된 후보를 다시 학습하지 않았으며, 저장 이후 중단까지의 연산만 다시 수행했습니다.','',
            '| 재개 후보 | 복원 epoch (1부터) | 복원 다음 step (0부터) |','|---|---:|---:|']
        lines += [f"| {e['candidate']} | {e['epoch']+1} | {e['next_step']} |" for e in resumes]
        lines.append('')
    if not train.get('selected_actual_counts'):
        lines+=['**추가 학습이 선택 기준을 넘지 못해 초기 가중치를 유지했다. 자료 확대를 성능 향상으로 보고하지 않는다.**','']
    lines += ['기존 프로세스 중단 전 train·protocol·감사와 데이터는 ignored private 복구 폴더에 보존했다. '
        '이전 스크립트에는 optimizer·step 재개 상태가 없어, 자료와 selection dev를 고친 뒤 깨끗이 재시작했다. '
        '수정된 스크립트는 이후 중단에 대비해 모델·optimizer·RNG·step 체크포인트를 저장한다.','',
        '출력은 recall_relevant 및 newer_value·same_task·throwaway·unrelated다. 입력 상한은 특수 토큰을 포함해 128토큰, '
        '회상 후보는 10개다. 회상 @k는 주어진 후보 안에서의 순위 정확도이며 최종 답변 정확도와 구별한다.','',
        '## 실제 출처 채굴과 지원량','',
        'Taskmaster는 동일 대화의 annotation 슬롯과 명시적 변경 신호, 코딩은 성공한 동일 파일·심볼의 재편집과 '
        '리터럴 변경, AI Hub는 같은 세션·화자의 실제 이전 발화와 명시적 값 정정, WildChat은 같은 대화의 '
        '동일 수치 제약 재진술로 후보를 만들었다. 인사·감사·수락만 있는 양쪽 발화는 throwaway로 채굴했다. '
        '내용 있는 요청에 붙은 단순 거절, 확인할 수 없는 오류·재시도는 자동 폐기 정답으로 만들지 않았다.','',
        'AI Hub 원문·요약·파생 텍스트는 로컬 Python에서만 처리했고 외부 감사 전송은 0건이다. '
        '코딩 궤적은 실제 실행된 에이전트 편집 기록이며, 사람 대화로 간주하지 않고 합성 노출 상한에 포함했다. '
        '첫 인사처럼 같은 대화에 앞선 교환이 없는 경우에는 동일 분할의 독립된 실제 기존 기억 교환과 짝지었다. '
        '이 throwaway 쌍은 새 교환 전체의 비보존성에 대한 구조 라벨이며 두 원본 대화가 시간적으로 이어졌다는 뜻은 아니다.','',
        '| 출처 / 분할 / 언어 / 관계 | 채택 쌍 n |','|---|---:|']
    lines += [f'| {k} | {n} |' for k,n in sorted(manifest['save_counts'].items())]
    if (OUT/'wildchat-row-census.json').exists():
        census=read(OUT/'wildchat-row-census.json')
        lines+=['',f"검사 범위는 Taskmaster {mining['statistics']['taskmaster/dialogues_scanned']:,}대화, "
            f"AI Hub 라벨 파일 {mining['statistics']['aihub/files_scanned']:,}개, 코딩 {mining['statistics']['coding/trajectories_scanned']:,}궤적, "
            f"WildChat 고정 inventory {census['shards']}샤드·원본 {census['total_rows']:,}행이다. "
            'WildChat 공식 데이터셋 명칭의 규모와 실제 이 고정 Parquet inventory의 행 수를 구분한다.']
    lines+=['','| 관계 | 실제 출처 train 쌍 | 목표 |','|---|---:|---:|']
    for label in ('newer_value','throwaway'):
        lines.append(f"| {label} | {coverage['train_real_source_pairs'].get(label,0)} | 1500 |")
    lines+=['','| 출처 | newer_value train | newer_value dev | newer_value held-out | throwaway train | throwaway dev | throwaway held-out |','|---|---:|---:|---:|---:|---:|---:|']
    for source in ('taskmaster','coding','wildchat','aihub_daily','aihub_tech','oasst2'):
        values=[]
        for label in ('newer_value','throwaway'):
            for fold in ('train','selection_dev','heldout'):
                values.append(sum(n for k,n in manifest['save_counts'].items() if k.split('/')[0]==source and k.split('/')[-1]==label and
                    (k.split('/')[1].endswith('_heldout') if fold=='heldout' else k.split('/')[1]==fold)))
        lines.append('| '+source+' | '+' | '.join(map(str,values))+' |')
    if coverage['train_shortfalls']:
        lines+=['', 'newer_value 부족의 직접 원인은 Taskmaster·WildChat 새 규칙의 독립 감사 탈락, 짧은 모델 입력에서 값이 보이지 않는 후보 제외, 코딩 저장소 전체의 dev/held-out 분리입니다. '
            f"사람 대화 train은 {coverage['train_human_dialogue_pairs'].get('newer_value',0)}개, 실행된 코딩 에이전트 train은 "
            f"{coverage['train_executed_agent_coding_pairs'].get('newer_value',0)}개입니다. 코딩 기록을 사람 대화의 확보량으로 해석할 수 없습니다."]
        lines+=['','**train 목표 미달:** 고정한 원본 구조·입력 가시성·그룹 분리·독립 감사 조건에서 채택 가능한 최대 확보량이다. '
            '생성 문장이나 반복 복제본으로 1,500개를 채우지 않았다. 출처별 검사 수와 제외 수는 relation-mining.json에 있다.']
    lines+=['','| 선택 dev 언어 | newer_value | same_task | throwaway | unrelated |','|---|---:|---:|---:|---:|']
    for lang in ('English','Korean'):
        lines.append('| '+lang+' | '+' | '.join(str(coverage['selection_counts'].get(lang+'/'+label,0)) for label in LABELS)+' |')
    if coverage['selection_shortfalls']:
        lines+=['','50쌍 미만인 언어×관계는 relation-coverage.json에 실제 분모를 기록했다. '
            '표본이 부족한 관계의 일반화를 입증한 것으로 해석할 수 없다.']
    lines+=['','기존 held-out은 train이나 selection으로 옮기지 않았다. 새로운 selection은 고정 해시로 source group 전체를 '
        '배정한 뒤, 지원이 부족한 언어·관계는 모델 점수를 보지 않고 정답 라벨로 계층화해 그룹 전체를 추가했다. '
        '코딩 저장소와 WildChat raw IP 연결 성분은 함께 이동했으며 중복 원문이 여러 분할에 남지 않도록 train 복제 단위를 제외했다. '
        '각 언어·관계에서 최대 100쌍을 고정 해시로 골랐다. 한국어와 혼용 한국어는 선택 점수에서 묶고 표에서는 분리했다. '
        '각 언어 점수는 기존 선택 회상 @1과 네 관계 macro-F1의 평균이다. 관계가 없으면 그 F1을 0으로 계산하고 지원량을 공개해 '
        '1–2개 관계의 평균이 전체 네 관계 점수처럼 높아지는 문제를 막았다.','',
        '## 새 규칙의 독립 감사','',
        f"Codex 총 시작 호출은 {audit['calls'].get('started',0)}/300회다. 실패·중단 호출도 포함했다. "
        '기존 통과 데이터의 감사는 보존하고, 추가된 출처×관계마다 2% 이상·가능하면 최소 30개를 별도로 고정 표본 추출했다. '
        '90% 미만인 추가 셀은 제외하고, 모델이 제시한 정정 라벨은 정답으로 재사용하지 않았다. '
        'AI Hub 수치는 독립 로컬 일관성 검사이며 외부 모델·사람의 의미 정확도 평가가 아니다. '
        'AI Hub same_task는 공유 단어만으로 채택하지 않고 앞선 계획·작업 등을 가리키는 명시적 참조로 제한했다. '
        'WildChat same_task는 같은 실제 파일·선언 심볼, 코드 참조, 추가·설명·테스트 의도를 함께 요구했다. '
        '변경 신호 없이 수치만 다른 WildChat 재진술은 실제 지시·요청이어야 하며, 숫자만 바뀐 가격·산술 질문은 제외했다.','',
        '| 추가 출처 / 관계 | 후보 n | 감사 n | 일치율 % | 채택 | 방식 |','|---|---:|---:|---:|---|---|']
    for key,v in sorted(audit['added_cells'].items()):
        lines.append(f"| {key} | {v['n']} | {v['sample_n']} | {pct(v['agreement'])} | {v['retained']} | {v['audit_kind']} |")
    if audit.get('taskmaster_courtesy_refinement'):
        refined=audit['taskmaster_courtesy_refinement']
        lines+=['',f"Taskmaster throwaway의 첫 후보군 {refined['previous_population_n']}개는 독립 표본 {refined['previous_sample_n']}개에서 "
            f"{pct(refined['previous_agreement'])}%로 탈락했습니다. 예약 결정을 담을 수 있는 yes/no/승인 전용 발화를 규칙으로 제외하고, "
            '기존 감사 표본과 겹치지 않는 새 표본으로 다시 감사했습니다. 두 시도의 호출을 모두 300회 예산에 포함했습니다.']
    lines+=['', '호출별 상태·소스·항목 수·프롬프트 해시는 audit-call-ledger.json에 기록했습니다. 프롬프트 원문은 포함하지 않습니다.']
    lines+=['','영어와 한국어는 각 지원 층에서 2% 이상·가능하면 최소 30개를 감사했다. 전체 셀을 통과해도 언어 층 일치율이 90% 미만이면 그 층의 신규 행을 제외했다.','',
        '| 출처 / 관계 | 언어 | 감사 n | 일치율 % | 신규 층 채택 |','|---|---|---:|---:|---|']
    for key,v in sorted(audit['added_cells'].items()):
        for lang,lv in v.get('language_checks',{}).items():
            lines.append(f"| {key} | {lang} | {lv['sample_n']} | {pct(lv['agreement'])} | {lv['retained']} |")
    lines+=['','## 실제 학습과 자원','',
        f"batch 4·round3 {thread_map['round3']}스레드·original_base {thread_map['original_base']}스레드·BelowNormal로 한 번에 후보 하나만 학습했다. 고유 train 행의 epoch 내 최대 노출은 3회이고, "
        '코딩과 round3 합성 재생을 합친 저장 노출은 매 완성 batch에서 30% 이하다. 최대 3 epoch, 최소 1 epoch 후 '
        '개선 없는 선택 검사 네 번으로 조기 종료했다. 선택에 평가용 벤치마크를 사용하지 않았다.','',
        '| 초기값 / 조건 | 초기 선택 % | 최선 선택 % | 마지막 epoch | 행 노출 | 고유 행 | 합성 저장 % |','|---|---:|---:|---:|---:|---:|---:|']
    for key,state in train['candidates'].items():
        best=max([state['initial_dev']['selection_score']]+[c['dev']['selection_score'] for c in state['checks']])
        counts=state['actual_counts'];sv={k:n for k,n in counts.items() if k.startswith('save/')}
        syn=sum(n for k,n in sv.items() if k.split('/')[1] in ('coding','round3_synthetic'))
        lines.append(f"| {key} | {pct(state['initial_dev']['selection_score'])} | {pct(best)} | {state['checks'][-1]['epoch_fraction']:.2f} | {sum(counts.values())} | {state['unique_training_rows']} | {pct(syn/sum(sv.values()))} |")
    lines+=['','| epoch | 학습 행 노출 | 고유 행 | 고유 행 최대 반복 |','|---|---:|---:|---:|']
    for e in preflight['epochs']:lines.append(f"| {e['epoch']} | {e['n']} | {e['unique_rows']} | {e['max_uses_per_unique_row']} |")
    lines+=['', '| 후보 | 학습 스레드 | 실제 batch | 유효 batch | 우선순위 |','|---|---:|---:|---:|---|']
    for key,state in train['candidates'].items():
        lines.append(f"| {key} | {state.get('threads',thread_map[key.split('/')[0]])} | {state.get('batch',4)} | {state.get('effective_batch',4)} | BelowNormal |")
    if settings.get('resource_amendment_sha256'):
        lines+=['', '사용자의 자원 확대 지시에 따라 진행 중이던 round3/full을 끝낸 뒤 후보 경계에서만 실행 프로세스를 넘겼다. '
            f"현재 후보의 재시작 없이 이후 original_base 후보는 물리 코어 {thread_map['original_base']}개를 사용했다. batch와 유효 batch는 모두 4로 유지했으므로 gradient accumulation은 1회다. "
            '학습률·자료·optimizer·중단 기준은 바꾸지 않았다. 변경 증거와 코드 차이는 resource-amendment.json, 실제 자원 표본은 training-resource.json에 있다. '
            '평가 및 속도 측정은 기존 비교 절차의 스레드 설정을 유지했다.']
    lines+=['', '선택 모델 교체와 patience 초기화에는 점수 0.002 초과 개선이 필요합니다. 후보별 최선 관측값이 조금 높더라도 이 문턱을 넘지 못하면 기존 선택 모델을 유지합니다.']
    distinct=read(OUT/'training-input-dedup.json')
    lines+=['','| 관계 | 준비 입력이 다른 실제 출처 train 쌍 |','|---|---:|']
    for label in LABELS:lines.append(f"| {label} | {distinct['real_source_save_unique_by_relation'][label]} |")
    lines+=['','서로 다른 원본 ID라도 준비된 입력 두 개가 같으면 같은 행으로 묶었다. 정답이 충돌하는 입력은 버렸고, '
        '이 입력 지문별로 epoch 내 최대 3회만 학습했다. 원본 실제 쌍 수·준비 입력 고유 수·optimizer 노출 수를 구분한다.']

    lines+=['', '| 후보 | 저장 관계 | 사람 대화 노출 | 코딩 에이전트 노출 | round3 합성 재생 노출 | 관계 내 합성 비중 % |',
        '|---|---|---:|---:|---:|---:|']
    exposure_states=list(train['candidates'].items())+[('선택 체크포인트',{'actual_counts':train.get('selected_actual_counts',{})})]
    for key,state in exposure_states:
        for target,label in enumerate(LABELS):
            exposure=Counter()
            for cell,n in state['actual_counts'].items():
                parts=cell.split('/')
                if parts[0]=='save' and parts[-1]==str(target):exposure[parts[1]]+=n
            coding=exposure['coding'];synthetic=exposure['round3_synthetic'];total=sum(exposure.values())
            lines.append(f'| {key} | {label} | {total-coding-synthetic} | {coding} | {synthetic} | {pct((coding+synthetic)/total if total else None)} |')
    lines+=['', '노출은 완료한 전체 학습 구간의 합계입니다. 전체 저장 노출의 합성 상한이 30%여도 특정 희소 관계가 대부분 합성일 수 있으므로, 관계별 비중을 따로 공개합니다. '
        '이 비중은 실제 사람 대화 newer_value 부족을 해소했다는 증거가 아닙니다.']

    lines+=['','TEST에서 비교한 것은 고정된 round2·round3와 selection dev로 잠근 round4b 모델입니다. '
        '아래 승자는 TEST 관측 결과이며 체크포인트를 다시 선택하는 기준으로 쓰지 않았습니다.','',
        '| TEST 지표 (전체) | 최고 모델 | round2 % | round3 % | round4b % |','|---|---|---:|---:|---:|']
    for metric,value in test_winners.items():
        lines.append('| '+metric+' | '+', '.join(value['winners'])+' | '+' | '.join(pct(value['scores'][n]) for n in names)+' |')
    lines+=['','여섯 후보 모두의 개별 TEST 승자는 확인할 수 없습니다. 기존 프로토콜은 전역 selection dev 개선 시의 가중치와 마지막 재개 체크포인트만 보존하며, '
        '나머지 후보의 최적 가중치는 남아 있지 않습니다. 저장되지 않은 후보의 TEST 결과를 추정하거나 TEST를 보고 재학습하지 않았습니다. '
        '기존 round2·round3의 F1은 동결된 혼동행렬의 정수 집계에서 유도했습니다.']

    def tables(title,splits):
        lines.extend(['','## '+title,'',
            '| 분할 | 언어 / 출처 | 지표 | n | round2 % | round3 % | round4b % |',
            '|---|---|---|---:|---:|---:|---:|'])
        for split in splits:
            tags=['all',*LANGS]
            tags+=sorted({k for v in ev.values() for job in ('recall','save') for k in v['splits'].get(split,{}).get(job,{})
                if k.startswith('source:') or (split=='probe' and k.startswith('domain:'))})
            for tag in tags:
                for job,metric,label in (('recall','@1','회상 @1'),('recall','@3','회상 @3'),('recall','@5','회상 @5'),('save','accuracy','저장 정확도'),('save','macro_f1','저장 macro-F1 (지원 관계)')):
                    vs=[ev[n]['splits'].get(split,{}).get(job,{}).get(tag,{}) for n in names]
                    count=vs[-1].get('n',0)
                    if count or (tag in ('all',*LANGS) and metric in ('@1','accuracy')):
                        lines.append(f'| {split} | {tag} | {label} | {count} | '+' | '.join(pct(v.get(metric)) for v in vs)+' |')
            lines.extend(['','| 분할 | 언어 / 출처 | 관계 | 정답 n | round2 재현율 % | round3 재현율 % | round4b 재현율 % |','|---|---|---|---:|---:|---:|---:|'])
            for tag in tags:
                for label in LABELS:
                    vs=[ev[n]['splits'].get(split,{}).get('save',{}).get(tag,{}).get('per_relation',{}).get(label,{}) for n in names]
                    lines.append(f"| {split} | {tag} | {label} | {vs[-1].get('n',0)} | "+' | '.join(pct(v.get('accuracy')) for v in vs)+' |')
            lines.append('')
    tables('1단계: 학습 분할',('train','real_train'))
    tables('2단계: 기존 합성 dev / test',('dev','test'))
    tables('3단계: unseen / old_heldout / probe',('unseen','old_heldout','probe'))
    tables('새 실제 출처 held-out과 selection dev',('wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout','selection_dev'))
    heldouts=('test','unseen','old_heldout','probe','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout')
    lines+=['','## 선택 모델: held-out 관계 × 언어 × 출처','',
        '합성·과거 분할의 출처는 동결된 history 명세의 원본 폴더이며, 새로 생성된 history는 round3_generated로 표시했습니다. '
        '정밀도·재현율·F1은 선택된 round4b int8 모델의 결과입니다.','',
        '| 분할 | 출처 / 언어 | 관계 | 정답 n | 정밀도 % | 재현율 % | F1 % |','|---|---|---|---:|---:|---:|---:|']
    for split in heldouts:
        for tag,value in ev['round4b']['splits'][split].get('save',{}).items():
            if not (tag=='all' or tag in LANGS or tag.startswith('source:')):continue
            for label in LABELS:
                relation=value.get('f1_per_relation',{}).get(label,{})
                lines.append(f"| {split} | {tag} | {label} | {relation.get('n',0)} | "+
                    ' | '.join(pct(relation.get(metric)) for metric in ('precision','recall','f1'))+' |')
    lines+=['','## 회상 출력만으로 same_task / unrelated 구분','',
        '`logits[0]`이 클수록 same_task로 해석해 AUC를 계산했습니다. newer_value·throwaway는 이 이진 진단에서 제외했습니다. '
        '최적 임계값 정확도는 해당 평가 분할의 정답을 사용한 사후 최댓값으로, 배포 임계값이나 학습·모델 선택에 사용하지 않았습니다. '
        '한 클래스만 있으면 AUC와 임계값 정확도를 표시하지 않습니다. 클래스 불균형은 다수 클래스 기준선과 함께 읽어야 합니다.','',
        '| 분할 | 언어 / 출처 | same_task n | unrelated n | AUC | 최적 임계값 정확도 % | 다수 기준선 % | 임계값 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for split,tags in ev['round4b'].get('relatedness_from_recall',{}).items():
        for tag,value in tags.items():
            if not value['n'] and tag not in ('all',*LANGS):continue
            auc='—' if value['auc'] is None else f"{value['auc']:.4f}"
            threshold='—' if value['best_threshold'] is None else f"{value['best_threshold']:.6g}"
            lines.append(f"| {split} | {tag} | {value['same_task_n']} | {value['unrelated_n']} | {auc} | "
                f"{pct(value['best_threshold_accuracy'])} | {pct(value['majority_baseline'])} | {threshold} |")
    if polarity:
        diagnostic={split:tags['all'] for split,tags in polarity['splits'].items()}
        synthetic,coding,probe=[diagnostic[s] for s in ('test','coding_heldout','probe')]
        lines+=['','### 회상 점수의 방향 점검','',
            f"합성 TEST의 반전 AUC는 {synthetic['reversed_auc']:.4f}이지만, 코딩 held-out의 raw AUC는 "
            f"{coding['raw_auc']:.4f}, probe의 방향 자유 AUC는 {probe['direction_free_auc']:.4f}입니다. "
            f"코딩의 사후 최적 정확도 {pct(coding['best_direction_accuracy'])}%는 다수 기준선 "
            f"{pct(coding['majority_baseline'])}%와 함께 읽어야 합니다. 합성 분할의 반전 분리력이 실제 출처 전체로 이어지지는 않았습니다.",
            f"AI Hub 이진 진단의 same_task는 {diagnostic['aihub_heldout']['same_task_n']}개이며, "
            f"Taskmaster의 unrelated는 {diagnostic['taskmaster_heldout']['unrelated_n']}개입니다. "
            '이 지지량으로 해당 출처의 일반적인 분리력을 확정할 수 없습니다.','',
            'synthetic TEST의 raw AUC가 0.5보다 낮아 동일한 int8 배치 문맥으로 모든 held-out 저장 점수를 다시 계산했습니다. '
            '원래 AUC 재현을 확인한 뒤, 큰 점수·작은 점수 각각을 same_task로 보는 임계값을 비교했습니다. '
            '방향까지 평가 정답으로 고른 값은 사후 상한입니다. 높은 반전 AUC만으로 배포 방향이나 임계값을 정할 수 없으며, '
            '출처·언어마다 방향이 일관되는지와 독립 gold dev에서의 검증이 필요합니다.','',
            '| 분할 | 언어 / 출처 | raw AUC | 반전 AUC | 큰 점수 정확도 % | 작은 점수 정확도 % | 사후 최선 방향 | 사후 최선 정확도 % |',
            '|---|---|---:|---:|---:|---:|---|---:|']
        for split,tags in polarity['splits'].items():
            for tag,value in tags.items():
                if value['raw_auc'] is None:continue
                lines.append(f"| {split} | {tag} | {value['raw_auc']:.4f} | {value['reversed_auc']:.4f} | "
                    f"{pct(value['higher_threshold_accuracy'])} | {pct(value['lower_threshold_accuracy'])} | "
                    f"{value['best_direction']} | {pct(value['best_direction_accuracy'])} |")
    lines+=['','분모 0은 —로 표시했다. 평가 표의 macro-F1은 그 분할에서 정답이 있는 관계의 평균이며 전체 네 관계 지원을 뜻하지 않는다. '
        '선택 점수는 별도로 고정한 네 관계 평균을 사용한다. probe의 seed bank·apiary 등 도메인은 기존 고정 분할을 그대로 평가했다. '
        '표의 train은 기존 학습 자료, real_train은 이번 채택 출처의 train이다. train 결과와 selection dev는 독립 검증이 아니며, '
        '평가 전용 분할과 새 source held-out을 따로 읽어야 한다. 모든 혼동행렬·F1·다수 기준선·입력 부족 수는 report.json에 있다.','',
        '## int8 내보내기·속도·RAM','',
        f"로컬 int8 ONNX: `{export['model_path']}` ({export['model_bytes']/1e6:.1f}MB), SHA-256 `{export['model_sha256']}`. "
        f"SentencePiece SHA-256 `{export['sentencepiece_sha256']}`. 앱 연결·push·tag·release·외부 업로드는 수행하지 않았다.",'',
        '| 모델 | 언어 | TOP10 중앙값 s | p95 s | 상주 증가 MB | 상주 최대 MB |','|---|---|---:|---:|---:|---:|']
    for n,s in speed.items():
        for lang,v in s['recall'].items():
            lines.append(f"| {n} | {lang} | {v['median_seconds']:.3f} | {v['p95_seconds']:.3f} | {s['resident_delta_peak_bytes']/1e6:.1f} | {s['resident_peak_bytes']/1e6:.1f} |")
        lines.append(f"\n{n} 저장 중앙값 {s['save']['median_seconds']:.3f}s, p95 {s['save']['p95_seconds']:.3f}s; int8 {s['weights_bytes']/1e6:.1f}MB.\n")
    lines+=['별도 프로세스의 동일 SentencePiece·batch1 경로로 회상 2스레드, 저장 1스레드를 사용했다. '
        '세 모델을 같은 입력·절차로 순차 재측정했으며 측정 전후 호스트 부하도 기록했다. 전체 RAM은 Python/ORT를 포함한다.','',
        '| 변환 | 최대 logit 차이 | 저장 argmax 일치 |','|---|---:|---|']
    for key,v in export['parity'].items():lines.append(f"| {key} | {v['max_abs_logits_difference']:.6g} | {v['save_argmax_equal']} |")
    lines+=['','FP32는 PyTorch 허용 오차 검사를 거쳤고 성능 표는 실제 int8로 측정했다. 네 parity 입력은 전체 정확도 검사를 대신하지 않는다.','',
        '## 출처와 보존','',
        '- Taskmaster-1: Google Research, CC BY 4.0. 고정 revision과 원본 해시는 taskmaster-source.json.',
        '- SWE-rebench OpenHands trajectories: Nebius, CC BY 4.0, 에이전트 생성. 코딩 저장소 전체 분리.',
        '- WildChat: AllenAI, ODC-BY 1.0. 기존 raw hashed-IP 그룹을 상속하며 동일인이라고 추정하지 않음.',
        '- AI Hub 71678/71674: 승인된 로컬 원본만 처리, 외부 원문·파생 텍스트 전송 0건.',
        '- LongMemEval·LoCoMo·HELD_OUT·probe는 학습 및 선택에 사용하지 않음.',
        '- 원문·파생 문장·가중치·토크나이저·체크포인트는 git에서 제외. 코드·ID·해시·집계만 로컬 커밋.',
        '', '단일 seed 실험이며 자료·선택 기준·학습이 함께 달라졌다. 각 변경의 인과 효과를 분리한 실험은 아니다.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'design-note.md').write_text('# round4b 복구 실험\n\n'+
        f"선택 `{train['selected_epoch']}`, 점수 {pct(train['best_dev_score'])}%. "+
        '관계 지원량·6개 후보·세 평가 단계·신규 held-out·int8·속도·RAM은 README.md와 report.json 참조.\n',encoding='utf-8')
