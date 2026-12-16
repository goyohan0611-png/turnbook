"""Aggregate Korean handover; never copy text/rationales into tracked artifacts."""
from collections import Counter
from pathlib import Path
import json

from librarian_round5_data import OUT,OLD,PILOT,PRIVATE,DECISIONS,h,read,rows,write,digest,coverage,lower


def licenses():
    sources=read(PILOT/'sources.json')['sources']
    result=[]
    for src in ('wildchat','oasst2'):
        x=sources[src]
        result.append({'source':src,'repository':x['repo'],'revision':x['revision'],'parquet_revision':x['parquet_revision'],
                       'license':x['license'],'url':x['url'],'use':'gold / historical pool meaning relabeling'})
    for src in ('taskmaster','coding'):
        x=read(OLD/(src+'-source.json'))
        result.append({'source':src,'repository':x['source'],'revision':x['revision'],'license':x['license'],
                       'url':x['card_url'],'agent_generated':src=='coding','use':'gold / historical pool meaning relabeling'})
    for src in ('multiwoz','sgd','wos'):
        x=read(OUT/(src+'-source.json'))
        result.append({'source':src,'repository':x['repository'],'revision':x['revision'],'license':x['license'],
                       'url':x['license_url'],'use':'human-slot candidates; two-pass meaning checked; whole-dialogue gold reservation'})
    survey=[
      {'source':'DKTC','url':'https://github.com/tunib-ai/DKTC','license':'CC-BY-NC-SA-4.0',
       'revision':'03be25e47b7b44b0b7d3a84c6710004d2c6f90d3','origin':'human crowdsourced dialogues',
       'research_use':'noncommercial research allowed with attribution/share-alike',
       'status':'조사만 수행하고 사용하지 않음; 화자 출처 확인이 필요하며 일반 test 대화에 AI Hub 계보 가능성 있음'},
      {'source':'songys/Chatbot_data','url':'https://github.com/songys/Chatbot_data','license':'MIT',
       'origin':'author states artificial single-turn Q/A','status':'제외: 인공 작성 자료이며 시간 순서가 있는 다중 턴 출처가 없음'},
      {'source':'junelee/sharegpt_deepl_ko','url':'https://huggingface.co/datasets/junelee/sharegpt_deepl_ko',
       'license':'CC-BY-2.0-KR claimed in project; upstream provenance not independently licensed here',
       'origin':'DeepL translation of ShareGPT','status':'제외: 기계 번역이며 실제 한국어 원문 대화가 아님'},
      {'source':'jihyoung/ConversationChronicles','url':'https://huggingface.co/datasets/jihyoung/ConversationChronicles',
       'license':'CC-BY-4.0','origin':'generated English dialogues','status':'제외: 생성된 영어 대화이며 실제 한국어 대화가 아님'},
      {'source':'AI Hub 71678 / 71674','url':'https://www.aihub.or.kr/','license':'AI Hub approved local use terms',
       'origin':'authorized local source','status':'로컬 rule-labeled만 사용; 외부 전송 및 공개 gold 보충에 사용하지 않음'}]
    write(OUT/'licenses.json',{'sources':result,'korean_dialogue_survey':survey,'raw_text_included':False})
    return result,survey


def table_counts(seq):
    c=Counter((p.get('split',p.get('gold_half','gold')),p['source'],p['language'],p['label_method']) for p in seq)
    return '\n'.join('| '+' | '.join((*k,str(n)))+' |' for k,n in sorted(c.items()))


def main():
    lower()
    # Keep committed artifact bytes equal to their recorded hashes on Windows.
    # Private files retain their exact original bytes and hashes.
    for path in OUT.glob('*.json'):
        data=path.read_bytes();normalized=data.replace(b'\r\n',b'\n')
        if normalized!=data:path.write_bytes(normalized)
    sources,survey=licenses()
    g=read(OUT/'gold-manifest.json');d=read(OUT/'data-manifest.json')
    gold=list(rows(PRIVATE/'gold-3way.jsonl'));train=list(rows(PRIVATE/'train-3way.jsonl'));sel=list(rows(PRIVATE/'selection-3way.jsonl'))
    half_coverage=Counter()
    for p in gold:
        for decision,value in p['labels'].items():
            half_coverage['/'.join((p['gold_half'],p['language'],p['source'],decision,str(value).lower()))]+=1
    write(OUT/'gold-half-coverage.json',{'counts':dict(half_coverage),'raw_text_included':False})
    hard=Counter()
    for phase,seq in (('gold',gold),('train',train),('selection',sel)):
        for p in seq:
            if p['label_method']=='rule-labeled':continue
            if p['mining_stratum'] in ('same_repository_different_trajectory','same_conversation_new_topic_or_restatement'):
                key='/'.join((phase,p['source'],p['language'],p['mining_stratum']))
                hard[key+'/n']+=1
                hard[key+'/related_'+str(p['labels']['related']).lower()]+=1
                hard[key+'/supersedes_'+str(p['labels']['supersedes']).lower()]+=1
    write(OUT/'hard-cases.json',{'counts':dict(hard),'strata_are_mining_hints_not_labels':True,'raw_text_included':False})
    prior_train={h(p['existing']+'\0'+p['new']) for p in rows(OLD/'private/save.jsonl') if p['split']=='train'}
    origins={}
    for p in train+sel:
        if p['label_method']!='two-pass-meaning' or p['structural_label'] is None:continue
        old=p['structural_label']
        origin='retained_round4b_train' if p['id'] in prior_train else 'round4b_candidate_not_retained'
        key='/'.join((origin,p['source'],old));c=origins.setdefault(key,Counter());c['n']+=1
        expected={'related':old in ('same_task','newer_value'),'throwaway':old=='throwaway',
                  'supersedes':old=='newer_value' if old in ('same_task','newer_value') else None}
        changed=False
        for decision,value in expected.items():
            if value is None:continue
            if decision=='supersedes' and p['labels'][decision] is None:
                c['supersedes_gated_out']+=1;continue
            c[decision+'_n']+=1;c[decision+'_flip']+=p['labels'][decision]!=value
            changed|=p['labels'][decision]!=value
        c['any_flip']+=changed
    write(OUT/'structural-flips-by-origin.json',{'counts':{k:dict(v)|{'any_flip_rate':v['any_flip']/v['n']} for k,v in origins.items()},'raw_text_included':False})
    annotation={pass_id:{x['id']:x for x in rows(PRIVATE/('labels-'+pass_id+'.jsonl'))} for pass_id in ('A','B')}
    dst=Counter();stats={}
    for src in ('multiwoz','sgd','wos'):
        seq=[p for p in rows(PRIVATE/'dst-candidates.jsonl') if p['source']==src and all(p['id'] in annotation[k] for k in ('A','B'))]
        counts=Counter()
        for p in seq:
            a,b=(annotation[k][p['id']] for k in ('A','B'))
            counts['checked']+=1
            for pass_id,x in (('A',a),('B',b)):
                counts[pass_id+'_supersedes_agree']+=x['supersedes']==p['slot_labels']['supersedes']
                counts[pass_id+'_unrelated_gate_null']+=x['supersedes'] is None
                counts[pass_id+'/slot_'+str(p['slot_labels']['supersedes']).lower()+'/meaning_'+str(x['supersedes']).lower()]+=1
            counts['slot_positive' if p['slot_labels']['supersedes'] else 'slot_negative']+=1
            if all(a[d]==b[d] for d in DECISIONS) and not a['uncertain'] and not b['uncertain']:
                counts['consensus']+=1
                counts['consensus_slot_supersedes_agree']+=a['supersedes']==p['slot_labels']['supersedes']
        assert counts['checked']>=200,'DST_MINIMUM_200_CHECKS_MISSING_'+src
        stats[src]=dict(counts)|{'A_supersedes_agreement':counts['A_supersedes_agree']/counts['checked'],
                                'B_supersedes_agreement':counts['B_supersedes_agree']/counts['checked'],
                                'consensus_supersedes_agreement':counts['consensus_slot_supersedes_agree']/counts['consensus'] if counts['consensus'] else None}
    write(OUT/'dst-agreement.json',{'sources':stats,'raw_text_included':False,'method':'Independent semantic passes blind to slot annotations AND slot-derived labels; only raw exchange text and chronological IDs are supplied.'})
    lines=['# 사서 round 5 DATA 인계','',
      '모델 학습·가중치 생성·push·tag·release 없이 공개 실제 텍스트의 의미 라벨과 로컬 AI Hub 규칙 라벨을 준비했다. '
      '승인 설계 `docs/design/librarian-save-redesign.md`의 세 판단을 따른다. Claude의 40쌍 수동 확인이 남아 있다.','',
      '고정 gold를 먼저 이중 라벨링하고 동결한 후, 남은 예산으로 학습 풀을 재라벨링했다. '
      '두 호출은 `codex exec --ephemeral --ignore-user-config -m gpt-6.1-sol`로 실행했다. '
      'A/B는 독립 컨텍스트·다른 항목 순서·다른 교환 제시 순서·다른 판단 순서를 쓰며 상대 결과와 기존 구조 라벨을 보지 않는다. '
      'AI Hub는 입력 생성 전 차단한다. 실제 호출은 순차 실행, BelowNormal, 로컬 데이터 작업 스레드 상한 4다.','',
      'DST의 의미 검증에는 슬롯 상태·변경 슬롯·슬롯 유래 정답을 보여 주지 않았다. '
      '초기 슬롯 상태 노출 응답은 private에 보존하되 최종 라벨에서 제외하고 다시 확인했다. '
      '이 재확인과 중단 호출도 전체 호출 예산에 포함한다. '
      '희소·hard case를 층화한 gold는 서비스의 자연 발생 빈도를 추정하는 표본이 아니다.','',
      '## 고정 gold','',
      f"시도 {g['attempted_pairs']:,}쌍, 세 판단 모두 일치하고 불확실 표시가 없는 {g['n']:,}쌍을 채택했다. "
      f"선택용 {g['half_counts'].get('selection',0):,}쌍 / 보고 전용 {g['half_counts'].get('report',0):,}쌍이다. "
      '대화·저장소·원본 raw-IP 연결 성분과 교환 중복을 묶어서 절반을 분리했으며 이후 라운드에서 다시 추출하지 않는다. '
      '`gold-manifest.json`은 언어×판단×출처×값의 수와 불일치율·해시를 담고 원문은 담지 않는다.','',
      '| 언어 | 판단 | yes | no | yes 부족 | no 부족 |','|---|---|---:|---:|---:|---:|']
    for lang in ('English','Korean'):
        for dec in DECISIONS:
            a=g['coverage'].get(lang+'/'+dec+'/true',0);b=g['coverage'].get(lang+'/'+dec+'/false',0)
            lines.append(f'| {lang} | {dec} | {a} | {b} | {max(0,60-a)} | {max(0,60-b)} |')
    lines += ['',
      '`supersedes=null`은 두 번째 음성 클래스가 아니다. `related=false`라서 질문하지 않는 사례다. '
      'supersedes yes/no 분모에는 related=true인 쌍만 들어간다. 한국어 혼용은 Korean에 합산하고 각 행의 `language_detail`에 보존했다.','',
      '`private/gold-spotcheck.jsonl`은 고정 seed로 뽑은 40쌍으로 두 pass의 세 라벨·근거·원본 교환을 모두 담는다. '
      '수동 확인으로 오류가 발견되면 동결 gold를 조용히 덮어쓰지 말고 명시적 버전 변경과 해시 갱신을 해야 한다.','',
      '코딩 gold 469쌍은 저장소·쌍 연결 성분을 통째로 보존한 결과 report 절반에만 있다. '
      '코딩 gold로 임계값을 조정하거나 선택 정밀도를 주장하지 않는다. '
      '절반별 언어·출처·판단 지원량은 `gold-half-coverage.json`에 기록했다.','',
      '## 학습 인계 파일과 스키마','',
      '`private/train-3way.jsonl`과 `private/selection-3way.jsonl`은 한 줄에 한 교환 쌍인 UTF-8 JSONL이다. '
      '선택 파일은 학습 풀에서 그룹 전체로 떼어 낸 검증 자료와 기존 AI Hub selection 규칙 자료다. '
      '임계값 선택은 고정 gold의 selection 절반만 사용하고 gold report 절반으로 임계값·레시피를 고르지 않는다.','',
      '- `id`, `source`, `language`, `language_detail`, `agent_generated`, `split`, `component_ids`: 식별·분할·출처 메타데이터.\n'
      '- `existing`, `new`: 실제 교환 객체. `user`, `assistant`, `history`, `refs`, `exchange_sha256`, `header`, 편집 증거를 포함한다.\n'
      '- `labels.related`, `labels.throwaway`: boolean. `labels.supersedes`: related일 때 boolean, 아니면 null.\n'
      '- `label_method`: 공개 텍스트 `two-pass-meaning`, AI Hub `rule-labeled`. AI Hub에는 모델 pass가 없다.\n'
      '- `labels_by_pass`, `rationale`, `label_calls`: 공개 텍스트의 A/B 독립 판단과 호출 계보.\n'
      '- `structural_label`, `original_split`, `mining_stratum`: 비교·분석용이며 모델 입력으로 쓰지 않는다.\n'
      '- `dst_state`, `slot_labels`, `slot_evidence`: 슬롯 후보의 출처 증거이며 모델 입력이나 학습 정답으로 쓰지 않는다.','',
      '`first`는 새 교환, `second`는 기존 교환의 전체 user/assistant 문자열이다. '
      '`token_counts.first/second`는 round4b SentencePiece 토크나이저의 자르기 전 토큰 수, '
      '`pair_with_special_tokens`는 두 값의 합+4, `new_single_with_special_tokens`는 first+2다. '
      '`round4b_first/second`와 대응 토큰 수는 round4b의 62토큰 준비 방식을 재현한 별도 입력이다. '
      '`exceeds_128`로 전체 입력의 잘림을 직접 측정할 수 있다. 코딩 쌍의 existing/new에는 '
      '`path`, `symbol`을 별도 필드로 보존하며 원본이 제공하지 않는 값은 null이다.','',
      '**학습 주의:** related는 회상 관련도 `logits[0]`를 재사용하며 새로운 head/학습 target을 만들지 않는다. '
      'throwaway는 `new` 하나만 입력한다. supersedes는 related=true인 쌍만 학습한다. '
      '원문 전체에 대한 의미 라벨이므로 128토큰 입력에서 근거가 지워지는지 학습 전 확인해야 한다. '
      '이 DATA 단계에서는 토큰 잘림을 새로운 정답 규칙으로 사용하지 않았다. '
      '코딩 궤적은 실행된 에이전트 기록이며 사람이 작성한 대화 확보량으로 세지 않는다.','',
      '| 분할 | 출처 | 언어 | 라벨 방식 | 쌍 |','|---|---|---|---|---:|',table_counts(train+sel),'',
      '| 분할 | 언어 | 판단 | two-pass yes | two-pass no | rule-labeled yes | rule-labeled no |','|---|---|---|---:|---:|---:|---:|']
    for split,seq in (('train',train),('selection',sel)):
        for lang in ('English','Korean'):
            for decision in DECISIONS:
                counts=[sum(p['language']==lang and p['label_method']==method and p['labels'][decision] is value for p in seq)
                        for method in ('two-pass-meaning','rule-labeled') for value in (True,False)]
                lines.append('| '+' | '.join((split,lang,decision,*map(str,counts)))+' |')
    lines += ['',
      '## 구조 라벨 전환','',
      '기존 4분류를 비교용으로 related=(same_task 또는 newer_value), throwaway=(throwaway), '
      'supersedes=(newer_value; 기존 related 사례만 비교)로 매핑했다. '
      '기존 throwaway도 관련성 여부는 별개이므로 이 매핑과의 차이는 기존 설계의 정보 손실을 포함한다. '
      '다음 표는 이중 일치한 공개 텍스트만 집계한다. AI Hub는 rule-labeled이며 구조 매핑만 수행해 의미 전환율을 주장하지 않는다.','',
      '| 출처 / 기존 관계 | 이중 일치 n | 하나 이상 전환 n | 전환율 |','|---|---:|---:|---:|']
    for cell,v in sorted(d['structural_flips'].items()):
        lines.append(f"| {cell} | {v['n']} | {v['any_flip']} | {v['any_flip_rate']:.2%} |")
    lines += ['',
      '세 판단별 분모·전환 수는 `data-manifest.json`의 `structural_flips`에 있다. '
      '새 related 판단에서 제외된 사례는 supersedes 음성으로 세지 않고 `supersedes_gated_out`으로 표시했다. '
      '원래 채택된 round4b train과 탈락한 구조 후보의 전환율은 `structural-flips-by-origin.json`에 분리했다. '
      '코딩 같은 저장소·다른 궤적을 우선 채굴했으며 이어서 영어·한국어 newer_value 후보를 처리했다. '
      'round4b가 짧은 입력 가시성/구조 규칙으로 제외한 후보는 원문 의미로 다시 판단했다.','',
      '## 독립 pass 불일치','',
      '각 셀의 불일치율은 두 응답을 받은 모든 쌍을 분모로 삼는다. supersedes는 두 pass가 모두 related=true인 경우에만 비교한다. '
      '둘 중 하나가 unrelated이면 `not_jointly_related`로 따로 기록한다. '
      '판단 하나라도 다르거나 어느 한 pass가 uncertain이면 쌍 전체를 제외한다. AI Hub rule-labeled에는 이중 모델 불일치율이 없다.','',
      '| 풀 | 언어 / 출처 / 판단 | 비교 n | 불일치 n | 불일치율 |','|---|---|---:|---:|---:|']
    for phase,manifest in (('gold',g),('training',d)):
        for cell,v in sorted(manifest['disagreement'].items()):
            rate='N/A' if v['disagreement_rate'] is None else f"{v['disagreement_rate']:.2%}"
            lines.append(f"| {phase} | {cell} | {v.get('n',0)} | {v.get('disagree',0)} | {rate} |")
    lines += ['', '## 슬롯 주석과 의미 판단의 일치','',
      '각 DST 데이터셋에서 최소 200쌍 이상을 서로 독립인 두 pass로 확인했다. '
      '변경은 사용자가 먼저 설정한 같은 슬롯 값이 달라지는 시점, 음성은 관련 대화의 재진술·확인·새 슬롯 추가다. '
      '슬롯 변화는 후보만 만들고 최종 gold/train 라벨은 두 의미 pass가 모두 일치한 판단을 사용한다. '
      'WoS 대화 전체를 gold와 training으로 사전 분리해 한국어 gold supersedes 확보에 사용했다. '
      '슬롯 주석이 사람 정답을 제공하는 것은 supersedes 변화뿐이며 related/throwaway 정답으로 간주하지 않는다. '
      '의미 판단이 unrelated라서 supersedes=null인 경우도 슬롯 감사에서는 불일치로 세며 학습 음성으로 바꾸지 않는다.','',
      '| 출처 | 이중 확인 n | 슬롯 vs A supersedes 일치 | 슬롯 vs B supersedes 일치 | 의미 pass 합의 n |','|---|---:|---:|---:|---:|']
    for src,v in stats.items():lines.append(f"| {src} | {v['checked']} | {v['A_supersedes_agreement']:.2%} | {v['B_supersedes_agreement']:.2%} | {v.get('consensus',0)} |")
    cap=d['dst_supersession_cap']
    lines += ['', f"학습 supersedes=yes 중 DST {cap['dst_positive_after_cap']}쌍, WildChat/coding/Taskmaster {cap['non_dst_positive_train']}쌍이다. "
              f"관련 있는 supersedes 학습 예제 전체도 DST {cap['dst_eligible_after_cap']}쌍 대 다른 공개 출처 {cap['non_dst_eligible_train']}쌍으로 절반 이하이다. "
              f"이중 일치·분할 후 50% 상한을 적용해 DST {cap['dropped']}쌍을 제외했다. "
              '슬롯 판단 상세는 `dst-agreement.json`, 채굴·라이선스·파일 해시는 `dst-mining.json` 및 각 `*-source.json`에 있다.']
    lines += ['', '새 교환의 원문 해시가 같은데 쌍에 따라 throwaway 판단이 달라지는 경우도 제외했다. '
              '관련 수는 각 불일치 셀의 `unit_context_conflict_n`이다. '
              '미확인 DST 후보는 슬롯 주석만으로 학습에 추가하지 않았다. '
              f"DST 후보 {d['dst_pool']['candidates']:,}쌍 중 두 pass로 확인하지 않은 {d['dst_pool']['not_yet_checked']:,}쌍이 남아 있다."]
    if (OUT/'coding-diagnostic.json').exists():
        diagnostic=read(OUT/'coding-diagnostic.json');v=diagnostic['semantic_adjudication']
        lines += ['', '## 코딩 held-out 259/455 진단','',
            'round4b int8의 원래 batch=4 예측과 4분류 혼동 행렬을 재현했다. '
            '구조상 unrelated 455쌍 중 same_task로 예측한 259쌍을 새 의미 라벨과 비교했다. '
            f"이중 의미 판단에서 관련으로 판정돼 구조 라벨이 틀린 사례 {v.get('old_structural_label_wrong',0)}쌍, "
            f"관련 없음으로 판정돼 기존 same_task 예측이 틀린 사례 {v.get('old_same_task_prediction_wrong',0)}쌍이다. "
            f"전체 unrelated 중 계보 제외·불일치·불확실로 확정하지 못한 것은 {v.get('not_adjudicated_or_disagreed',0)}쌍이다. "
            '확정 표본 밖으로 비율을 외삽하지 않는다. 기존 입력이 불충분했던 수는 `coding-diagnostic.json`에 따로 기록했다.']
    lines += ['',
      '## 격리·예산·미완료 범위','',
      '과거 round2–4b의 실제 사용 및 중단된 학습 스냅샷의 train/selection 그룹·교환 해시를 보수적으로 제외했다. '
      '원본 WildChat inventory 전체를 순회해 대화 중복과 사용자별 raw-IP의 전이 성분을 합쳤다. '
      '새 train/selection도 쌍 양쪽의 그룹 및 교환 중복을 검사한다. '
      'LongMemEval·LoCoMo·old HELD_OUT·probe의 원문·라벨·모델 점수는 학습/선택에 사용하지 않았다. '
      '`python -m unittest research/tests/test_librarian_round5_split.py`가 전이 IP·저장소·쌍 양쪽·중복 교환 회귀를 검사한다.','',
      f"Codex 시작 호출 {d['call_usage']['started']}/{d['call_usage']['max_calls']}회(실패/중단도 포함). "
      f"gold 시도 {d['gold_labeled_pairs']:,}쌍 + 학습 풀 시도 {d['labeled_pairs']:,}쌍, "
      f"학습 풀 이중 일치 채택 {d['consensus_retained']:,}쌍. "
      f"6,000쌍 예산은 공개 자료 의미 라벨 시도에 적용하며, 기존 로컬 AI Hub 규칙 매핑 {sum(p['label_method']=='rule-labeled' for p in train+sel):,}쌍은 별도 재사용이다. "
      f"재라벨 후보 풀 {d['candidate_pool']:,}쌍 중 {d['unlabeled_remaining']:,}쌍이 예산상 남았다. "
      '시작/완료/실패·토큰 사용·prompt SHA-256·항목 ID는 ignored `private/calls.jsonl`, '
      '호출 프롬프트·원응답·이벤트는 ignored `private/codex/`에 있다.','',
      'OASST2의 기존 round4b 실제 풀은 selection-only였으므로 이를 train으로 옮기지 않았다. '
      '새 고정 gold에는 독립 OASST2 나무를 사용한다. 각 출처가 모든 희소 클래스를 지원한다고 주장하지 않는다. '
      '부족한 gold 셀은 위 표와 `gold-manifest.json`에 실제 수로 공개하며 생성 문장/번역/복제로 채우지 않았다.','',
      '## 라이선스와 한국어 공개 대화 조사','',
      '| 사용 출처 | 라이선스 | 출처 문서 |','|---|---|---|']
    for x in sources:lines.append(f"| {x['source']} | {x['license']} | [원 출처]({x['url']}) |")
    lines += ['', '| 조사 대상 | 라이선스 | 판단 |','|---|---|---|']
    for x in survey:lines.append(f"| [{x['source']}]({x['url']}) | {x['license']} | {x['status']} |")
    lines += ['',
      '출처 revision·라이선스 조사 내역은 `licenses.json`에 있다. 외부 공개 자료도 원문은 git에 넣지 않으며 '
      'AI Hub 원문·파생 텍스트·번역·요약의 Codex/외부 전송은 0건이다. AI Hub는 모든 집계에서 rule-labeled로 표시한다.','',
      '## Claude 다음 단계','',
      '40쌍 수동 확인 → 부족 셀 검토 → 승인 설계의 소규모 pilot 비교. 본 작업은 학습을 수행하지 않았다. '
      '학습 시 round4b 선택 레시피 `round3/top3`를 참조하되 related에 새 target을 만들지 않는다. '
      '내보내기는 **QUInt8 + per_channel + reduce_range**를 사용하고 동일 분할의 FP32/int8를 나란히 보고한다. '
      'supersession은 삭제 대신 되돌릴 수 있는 표시이며 gold selection에서 거짓 supersession 0을 우선한다.','']
    token_lines=['## 토큰 잘림과 코딩 필드','',
      '아래 128 초과는 자르기 전 쌍 입력에 특수 토큰 4개를 더한 길이로 판단한다. '
      '코딩 필드는 쌍 양쪽을 각각 세며, 원본에서 얻을 수 없는 심볼은 null로 남겼다.','',
      '| 분할 | 라벨 방식 | 쌍 | 128 초과 | 코딩 측 수 | path 있음 | symbol 있음 |',
      '|---|---|---:|---:|---:|---:|---:|']
    for split,seq in (('gold',gold),('train',train),('selection',sel)):
        for method in sorted({p['label_method'] for p in seq}):
            part=[p for p in seq if p['label_method']==method]
            coding=[u for p in part if p['source']=='coding' for u in (p['existing'],p['new'])]
            token_lines.append(f"| {split} | {method} | {len(part)} | {sum(p['token_counts']['exceeds_128'] for p in part)} | {len(coding)} | {sum(bool(u.get('path')) for u in coding)} | {sum(bool(u.get('symbol')) for u in coding)} |")
    usage=d['call_usage']['tokens']
    token_lines += ['',f"호출이 반환한 usage 합계는 input {usage.get('input_tokens',0):,}, cached input {usage.get('cached_input_tokens',0):,}, "
      f"output {usage.get('output_tokens',0):,}, reasoning output {usage.get('reasoning_output_tokens',0):,} 토큰이다. "
      '중단되어 usage가 반환되지 않은 호출의 토큰은 이 합계에 포함됐다고 주장하지 않는다.','']
    at=lines.index('## 구조 라벨 전환');lines[at:at]=token_lines
    if (OUT/'language-audit.json').exists():
        qa=read(OUT/'language-audit.json')
        at=lines.index('## 고정 gold')
        lines[at:at]=['최종 gold 언어 QA는 공식 WildChat 사용자 턴 언어 메타데이터만 로컬로 확인했다. '
          f"비대상 언어 {qa['gold_pairs_excluded']}쌍을 제외하고 {qa['gold_pairs_retagged']}쌍의 언어를 바로잡았다. "
          '모델 학습·임계값 선택 전에 적용한 부분집합 수정이며 세 의미 판단은 변경하지 않았다. '
          f"복구 불가능한 과거 단위 표현 {qa['unattested_legacy_unit_representations']}개는 기존 언어 표기를 상속하며 재확인됐다고 주장하지 않는다. "
          '이전 해시와 버전 변경은 `gold-manifest.json`, 감사 범위는 `language-audit.json`에 남겼다.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf8',newline='\n')
    write(OUT/'handover.json',{'data_manifest_sha256':digest(OUT/'data-manifest.json'),'gold_manifest_sha256':digest(OUT/'gold-manifest.json'),
          'readme_sha256':digest(OUT/'README.md'),'training_performed':False,'human_spotcheck_pending':True,
          'export_recipe':{'weight_type':'QUInt8','per_channel':True,'reduce_range':True},'raw_text_included':False})


if __name__=='__main__':main()
