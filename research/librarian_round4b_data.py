"""Structural labels at scale; no model labels, translations, or repaired source rows.

AI Hub text is read by local Python only. Public outputs contain IDs/hashes/counts;
all exchanges, evidence spans, and input variants live in ignored private storage.
"""
from __future__ import annotations

import argparse
import difflib
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

from librarian_round4b_extract import DATA, DEST, OUT, lower, write
from librarian_round4b_sources import digest
from librarian_units import build_units, clip, prepared_pair
from librarian_units_data import tokenizer
from librarian_round4_data import safe_text, language, TECH

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = HERE/'runs/librarian-units-round3-20261109'
PILOT = HERE/'runs/librarian-round4-20261110'
PRIVATE = OUT/'private'
LABELS = ('newer_value','same_task','throwaway','unrelated')
SEED = 911104
LANGS = ('English','Korean','Korean with English technical terms')


def h(value):
    return hashlib.sha256(str(value).encode('utf-8')).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    if not Path(path).exists():
        return []
    # JSON permits literal Unicode line/paragraph separators inside strings.
    # JSONL records are separated by ASCII LF, not str.splitlines()'s broader
    # Unicode newline definition.
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').split('\n') if s.strip()]


def jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in data:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')


def tailclip(text, tok, budget):
    if len(tok.pieces(text)) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo+hi)//2
        if len(tok.pieces(text[mid:])) <= budget:
            hi = mid
        else:
            lo = mid+1
    return text[lo:]


def headtail(text, tok, budget):
    if len(tok.pieces(text)) <= budget:
        return text
    if budget <= 4:
        return clip(text,tok,budget)
    return clip(text,tok,(budget-1)//2)+' … '+tailclip(text,tok,(budget-2)//2)


def prepare(unit, tok, budget):
    """Question/label independent. Keep files before dates and both utterance ends.

    The old header-prefix clip erased file headers and a pure prefix erased final
    slot corrections. This version changes ONLY this run's input representation;
    historical three-tier evaluation continues to use its exact frozen inputs.
    """
    header = unit['header']
    parts = []
    if header.get('files_changed'):
        parts.append('Files: '+', '.join(str(p).replace('\\','/').rsplit('/',1)[-1] for p in header['files_changed']))
    if header.get('symbols_changed'):
        parts.append('Symbols: '+', '.join(item['name'] for item in header['symbols_changed']))
    if header.get('did'):
        parts.extend(header['did'])
    if header.get('date') not in ('unknown', None):
        parts.append('Date: '+str(header['date']))
    if header.get('project_folder') not in ('unknown', None):
        parts.append('Project: '+str(header['project_folder']))
    # Keep the complete short filename before project/date metadata. Applying
    # head/tail to a long full path kept the repository prefix and project tail
    # while erasing the actual file in 61% of the initial coding save inputs.
    prefix = clip('\n'.join(parts),tok,min(16,budget//4))
    available = max(0,budget-len(tok.pieces(prefix+'\nUser: \nAssistant: ')))
    ub = min(len(tok.pieces(unit['user'])),available//2)
    ab = min(len(tok.pieces(unit['assistant'])),available-ub)
    ub = min(len(tok.pieces(unit['user'])),available-ab)
    while True:
        text = prefix+'\nUser: '+headtail(unit['user'],tok,ub)
        text += '\nAssistant: '+headtail(unit['assistant'],tok,ab)
        if len(tok.pieces(text)) <= budget:
            return text
        if ub > ab:
            ub -= 1
        elif ab:
            ab -= 1
        else:
            return clip(text,tok,budget)


ACK_EN = re.compile(r"^(?:(?:hi|hello|hey|thanks|thank you|thank you very much|many thanks|you're welcome|you are welcome|welcome|bye|goodbye|good bye|see you|see you later|have a good day|have a nice day|ok|okay|sure|great|perfect|alright|all right|no problem|my pleasure|regenerate|please regenerate|try again|again)[\s!.,?…-]*)+$",re.I)
ACK_KO = re.compile(r'^(?:(?:안녕(?:하세요|히 계세요|히 가세요)?|감사합니다|감사해요|고마워요|고마워|고맙습니다|천만에요|별말씀을요|네|넵|예|응|알겠습니다|알겠어요|좋아요|수고하세요|수고하셨습니다|다시|다시 생성|재생성)[\s!.,?…~ㅋㅎ-]*)+$')
CHANGE_EN = re.compile(r'\b(?:actually|instead|change|changed|make that|rather|correction|no,|not .{1,35} but|switch|replace)\b',re.I)
CHANGE_KO = re.compile(r'(?P<old>[가-힣A-Za-z0-9_.-]{2,16})(?:에서|이 아니라|가 아니라|말고|대신)\s*(?P<new>[가-힣A-Za-z0-9_.-]{2,16})(?:으로|로)\s*(?:바꿨|바꾸었|변경했|옮겼|이사했|정했)')
KO_ATTR = {'residence':r'살|이사|거주|집', 'job':r'회사|직장|직업|이직|취직',
           'schedule':r'약속|예약|시간|날짜|일정', 'preference':r'좋아|취향|선호|즐겨',
           'device':r'기기|휴대폰|핸드폰|노트북|컴퓨터|모델'}


def is_ack(unit):
    if max(len(unit['user']),len(unit['assistant']))>160:
        return False
    return bool((ACK_EN.fullmatch(unit['user'].strip()) or ACK_KO.fullmatch(unit['user'].strip()))
                and (ACK_EN.fullmatch(unit['assistant'].strip()) or ACK_KO.fullmatch(unit['assistant'].strip())))


def safe_history(sessions):
    return all(safe_text(t['text']) for s in sessions for t in s['turns'])


class Builder:
    def __init__(self):
        self.tok = tokenizer()
        self.tok.enable_truncation(128)
        self.units, self.saves, self.questions = [], [], []
        self.stats = Counter()
        self.seen_content = {}
        self.histories = {}

    def history(self,source,key,sessions,split,domain,synthetic=False):
        if not sessions or not safe_history(sessions):
            self.stats[source+'/quarantine'] += 1
            return []
        hid = source+'-'+h(key)[:24]
        units,_ = build_units({'sessions':sessions},hid)
        kept = []
        for u in units:
            if not u['assistant'].strip() or not u['user'].strip():
                continue
            sig = h(u['user']+'\0'+u['assistant'])
            # Entire identical exchanges cannot appear in multiple splits.
            if sig in self.seen_content:
                self.stats[source+'/duplicate_exchange'] += 1
                continue
            self.seen_content[sig] = split
            u.update(source=source,split=split,domain=domain,synthetic=synthetic,
                     language=language(u['user']),group_sha256=h(source+':'+str(key)),exchange_sha256=sig)
            u['prepared_text'] = prepare(u,self.tok,96)
            u['prepared_save_text'] = prepare(u,self.tok,62)
            kept.append(u)
        # Deterministic unique unit limit is applied BEFORE relation mining.
        self.units.extend(kept)
        self.histories[hid] = kept
        return kept

    def pair(self,old,new,label,evidence):
        if old['split'] != new['split'] or old['id']==new['id']:
            return
        first,second = prepared_pair(new['prepared_save_text'],old['prepared_save_text'],self.tok)
        sufficient = True
        if label == 'newer_value':
            sufficient = evidence['old_value'].casefold() in second.casefold() and evidence['new_value'].casefold() in first.casefold()
        if label == 'same_task' and evidence.get('anchor'):
            anchor = evidence['anchor'].casefold()
            sufficient = anchor in first.casefold() and anchor in second.casefold()
        if not sufficient and new['split']=='train':
            self.stats[new['source']+'/pair_input_loss/'+label] += 1
            return
        pid = h(old['id']+'\0'+new['id']+'\0'+label)
        self.saves.append({k:new[k] for k in ('source','split','domain','language','synthetic','group_sha256')} |
                          {'pair_id':pid,'new':new['id'],'existing':old['id'],'first':first,'second':second,
                           'label':label,'input_sufficient':sufficient,'evidence':evidence})

    def recall(self,unit,query,answer,anchor,evidence,pool):
        # Candidates remain ten real units; whole-history pool preferred.
        # Exact anchor/value matches are all treated as relevant, never false negatives.
        if len(pool)<10 or not query.strip() or not answer.strip():
            return
        candidates = [unit]+sorted([u for u in pool if u['id']!=unit['id']],key=lambda u:h(query+u['id']))[:9]
        random.Random(h(query)).shuffle(candidates)
        records = []
        for c in candidates:
            relevant = c['id']==unit['id'] or (anchor.casefold() in c['user'].casefold() and answer.casefold() in c['user'].casefold())
            a,b = prepared_pair(query,c['prepared_text'],self.tok)
            records.append({'unit_id':c['id'],'first':a,'second':b,'label':int(relevant),'hard_negative':not relevant})
        sufficient = anchor.casefold() in unit['prepared_text'].casefold()
        if not sufficient and unit['split']=='train':
            self.stats[unit['source']+'/recall_input_loss'] += 1
            return
        self.questions.append({k:unit[k] for k in ('source','split','domain','language','synthetic','group_sha256')} |
                              {'qid':h(unit['id']+query),'query':query,'answer':answer,'kind':'structural_fact',
                               'top':10,'candidates':records,'input_sufficient':sufficient,'evidence':evidence})

    def generic(self,units):
        for old,new in zip(units,units[1:]):
            if is_ack(new):
                self.pair(old,new,'throwaway',{'rule':'both_utterances_match_closed_ack_lexicon',
                                              'old_id':old['id'],'new_id':new['id']})


def split_id(source,key):
    return source+'_heldout' if int(h(source+':'+str(key))[:8],16)%10 == 0 else 'train'


def taskmaster(b):
    records = []
    for path in sorted((OUT/'raw/taskmaster').glob('*.json')):
        records.extend(read(path))
    def correction_count(row):
        seen={}
        n=0
        for turn in row['utterances']:
            if turn['speaker']!='USER':
                continue
            slots=defaultdict(set)
            for seg in turn.get('segments',[]):
                for ann in seg.get('annotations',[]):
                    name=ann['name'].removesuffix('.accept')
                    if not name.endswith('.reject'):
                        slots[name].add(seg['text'].strip())
            for slot,vals in slots.items():
                if len(vals)!=1 or slot.startswith(('pizza_ordering.','coffee_ordering.')):
                    continue
                val=next(iter(vals))
                if slot in seen and seen[slot].casefold()!=val.casefold() and CHANGE_EN.search(turn['text']):
                    n+=1
                seen[slot]=val
        return n
    # Mine the entire 13,215-dialogue structure before the unit quota. Sampling
    # arbitrary short paths first recreated the pilot's tiny replacement count.
    records.sort(key=lambda r:(correction_count(r)==0,h(r['conversation_id'])))
    total = 0
    for row in records:
        if total>=5000:
            break
        key = row['conversation_id']
        turns = [{'role':u['speaker'].lower(),'text':u['text'],'source_index':u['index']} for u in row['utterances']]
        sessions = [{'date':'unknown','turns':turns}]
        us = b.history('taskmaster',key,sessions,split_id('taskmaster',key),'taskmaster-order-booking')
        if not us:
            continue
        b.generic(us)
        total += len(us)
        byturn = {u['refs'][0][1]:u for u in us}
        # A dialogue's annotations refer to one transaction. Different slot
        # questions/answers continue it, unless a shared slot changes value.
        for old,new in zip(us,us[1:]):
            if is_ack(new) or CHANGE_EN.search(new['user']):
                continue
            def annotated_domains(unit):
                idx=unit['refs'][0][1]
                return {a['name'].split('.')[0] for t in row['utterances'][idx:idx+2]
                        for seg in t.get('segments',[]) for a in seg.get('annotations',[])}
            common=annotated_domains(old)&annotated_domains(new)
            if len(common)==1:
                b.pair(old,new,'same_task',{'rule':'adjacent_annotated_turns_single_transaction',
                    'transaction_type':next(iter(common)),'dialogue_sha256':h(key)})
        prior = {}
        for i,turn in enumerate(row['utterances']):
            if turn['speaker']!='USER' or i not in byturn:
                continue
            unit = byturn[i]
            slots = defaultdict(set)
            for seg in turn.get('segments',[]):
                if seg.get('text') not in turn['text']:
                    continue
                for a in seg.get('annotations',[]):
                    name = a['name']
                    if name.endswith('.reject'):
                        continue
                    name = name.removesuffix('.accept')
                    slots[name].add(seg['text'].strip())
            for slot,values in slots.items():
                # Multiple alternatives or multi-valued toppings are ambiguous replacements.
                if len(values)!=1 or any(w in slot for w in ('topping','preference','reason','price','name.drink','name.pizza')):
                    continue
                val = next(iter(values))
                if len(val)<2 or len(val)>60:
                    continue
                if slot in prior:
                    old,oldval = prior[slot]
                    if old['id']==unit['id']:
                        continue
                    changed = oldval.casefold()!=val.casefold()
                    if changed and CHANGE_EN.search(unit['user']) and not slot.startswith(('pizza_ordering.','coffee_ordering.')):
                        b.pair(old,unit,'newer_value',{'rule':'user_singleton_slot_change_explicit_cue',
                            'slot':slot,'old_value':oldval,'new_value':val,'dialogue_sha256':h(key),
                            'old_turn':old['refs'][0][1],'new_turn':i})
                    elif not changed:
                        b.pair(old,unit,'same_task',{'rule':'same_dialogue_same_singleton_slot_and_value',
                            'slot':slot,'anchor':val,'dialogue_sha256':h(key)})
                prior[slot] = (unit,val)
                # Slot names are metadata; values only live in ignored rows.
                slot_words = slot.replace('_',' ').replace('.',' ')
                query = 'What '+slot_words+' did the user specify earlier?'
                if sum(val.casefold() in u['user'].casefold() for u in us)==1:
                    b.recall(unit,query,val,val,{'rule':'explicit_user_slot_span','slot':slot,
                             'value':val,'turn':i,'dialogue_sha256':h(key)},us)


def aihub(b):
    assert read(OUT/'aihub-extraction.json')['status']=='complete','AIHUB_EXTRACTION_RUNNING'
    assert read(OUT/'aihub-extraction.json')['canonical_split_paths'],'AIHUB_SPLIT_PATHS_REQUIRED'
    # All validation topics are selection-only: discard overlapping training topics.
    validation_topics = set()
    all_validation_topics=defaultdict(set)
    priority_files=[]
    files = sorted([p for kind in ('daily','tech') for split in ('training','validation')
                    for p in (DEST/kind/split).glob('*.json')],key=lambda p:h(str(p)))
    for path in files:
        row = json.loads(path.read_text(encoding='utf-8-sig'))
        kind='tech' if 'tech' in path.parts else 'daily'
        valid=path.parent.name=='validation'
        ti=row.get('topicInfo',{})
        topic=kind+':'+str(ti.get('smallCategory') or ti.get('mediumCategory') or ti.get('topicID',''))
        key=row.get('multisessionInfo',{}).get('multisessionID')
        explicit_change=any(CHANGE_KO.search(t.get('utterance','')) for s in row.get('sessionInfo',[])
                            for t in s.get('dialog',[]) if t.get('speaker')=='speaker1')
        priority_files.append((not explicit_change,h(str(path)),path,key,kind,valid,topic))
        if valid:
            all_validation_topics[kind].add(topic)
    for kind,topics in all_validation_topics.items():
        validation_topics.update(sorted(topics,key=lambda t:h('selection-topic:'+t))[:max(1,math.ceil(len(topics)/5))])
    counters = Counter()
    seen_episodes = set()
    metadata=[]
    for n,(_,_,path,key,kind,valid,topic) in enumerate(sorted(priority_files)):
        if not key or key in seen_episodes:
            continue
        seen_episodes.add(key)
        source = 'aihub_'+kind
        if valid and topic not in validation_topics:
            continue
        if not valid and topic in validation_topics:
            b.stats[source+'/training_topic_overlaps_validation']+=1
            continue
        split = 'selection_dev' if valid else split_id('aihub',key)
        # Cap selection at whole topics selected by a fixed topic hash, not by model score.
        # Keep about 10k KO units in total; report actual language mix rather than relabel.
        cap = 400 if valid else (600 if split=='aihub_heldout' else 4000)
        bucket = source+'/'+split
        if counters[bucket]>=cap:
            continue
        row = json.loads(path.read_text(encoding='utf-8-sig'))
        ss = sorted(row.get('sessionInfo',[]),key=lambda s:int(re.sub(r'\D','',str(s.get('nthSession','0'))) or 0))
        sessions = []
        for s in ss:
            turns=[]
            for t in s.get('dialog',[]):
                speaker = t.get('speaker')
                if speaker not in ('speaker1','speaker2'):
                    continue
                turns.append({'role':'user' if speaker=='speaker1' else 'assistant','text':t['utterance']})
            sessions.append({'date':'unknown','turns':turns})
        us = b.history(source,key,sessions,split,'aihub-topic-'+h(topic)[:16])
        if not us:
            continue
        counters[bucket]+=len(us)
        metadata.append({'history':us[0]['history'],'file':str(path),'sha256':digest(path)})
        b.generic(us)
        # Persona/fact changes require literal old/new values, same speaker,
        # same attribute, explicit completed-change cue, and different sessions.
        for new in us:
            if re.search(r'만약|할까|싶|가정|예를 들|수 있',new['user']):
                continue
            for m in CHANGE_KO.finditer(new['user']):
                ov,nv=m.group('old','new')
                if ov==nv:
                    continue
                attrs = [a for a,pat in KO_ATTR.items() if re.search(pat,new['user'])]
                if len(attrs)!=1:
                    continue
                old_matches = [u for u in us if u['refs'][0][0]<new['refs'][0][0] and ov in u['user']
                               and re.search(KO_ATTR[attrs[0]],u['user'])]
                if len(old_matches)==1:
                    b.pair(old_matches[0],new,'newer_value',{'rule':'cross_session_same_speaker_attribute_explicit_change',
                        'attribute':attrs[0],'old_value':ov,'new_value':nv,'episode_sha256':h(key),
                        'old_session':old_matches[0]['refs'][0][0],'new_session':new['refs'][0][0]})
        # Linked later sessions continuing an explicit, non-generic keyword.
        for j,s in enumerate(ss):
            keywords = sorted({k for value in s.get('sessionKeywords',[]) if isinstance(value,str)
                               for k in re.findall(r'[가-힣A-Za-z][가-힣A-Za-z0-9_-]{1,29}',value)
                               if k not in {'대화','이야기','관련','주제','대해서','대한','내용','그리고','등'}})
            prior_ids = {str(p.get('sessionID')) for p in ss[:j]}
            linked = bool(s.get('prevSessionID')) and str(s['prevSessionID']) in prior_ids
            for kw in keywords:
                earlier = [u for u in us if u['refs'][0][0]<j and kw in u['user']]
                later = [u for u in us if u['refs'][0][0]==j and kw in u['user']]
                if linked and earlier and later and re.search(r'지난|저번|이어서|그때|전에|말씀|계속',later[0]['user']):
                    if not CHANGE_KO.search(later[0]['user']):
                        b.pair(earlier[-1],later[0],'same_task',{'rule':'linked_later_session_explicit_continuation_keyword',
                            'anchor':kw,'episode_sha256':h(key),'old_session':earlier[-1]['refs'][0][0],'new_session':j})
                # Recall only explicitly carried previous-session facts, and a
                # unique user occurrence. No summary is substituted for a turn.
                previous_summary = s.get('prevAggregatedSummary',{})
                prev_text = json.dumps(previous_summary,ensure_ascii=False)
                if linked and kw in prev_text and len(earlier)==1:
                    target=earlier[0]
                    b.recall(target,'이전 세션에서 '+kw+'에 관해 무엇이라고 말했나요?',target['user'],kw,
                             {'rule':'previous_session_summary_and_explicit_user_fact','anchor':kw,
                              'episode_sha256':h(key),'question_session':j,'fact_session':target['refs'][0][0]},us)
        if n%2000==0:
            print(json.dumps({'source':'aihub','files_examined':n,'unit_counts':dict(counters)}),flush=True)
    b.stats.update({'aihub/'+k:v for k,v in counters.items()})
    jsonl(PRIVATE/'aihub-metadata-index.jsonl',metadata)
    write(OUT/'aihub-label-recovery.json',{'complete':True,'integrated_into_builder':True,
        'canonical_split_paths':True,'serialized_metadata_keywords_tokenized':True,
        'selected_episodes':len(metadata),'save_pairs':len(b.saves),'recall':len(b.questions),'aihub_text_external':False})
    write(OUT/'aihub-topic-isolation.json',{'validation_topic_ids_sha256':sorted(h(t) for t in validation_topics),
          'training_overlap_discarded':{k:v for k,v in b.stats.items() if 'training_topic_overlaps' in k},
          'episode_ids_examined':len(seen_episodes),'file_count':len(files),'content_exported':False})


def coding(b):
    import pyarrow.parquet as pq
    seen_instances=set()
    total=0
    for path in sorted((OUT/'raw/coding').glob('*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                if total>=4000:
                    return
                key=row['instance_id']
                if key in seen_instances:
                    continue
                seen_instances.add(key)
                repo=row['repo']
                trace=row['trajectory']
                prompts=[t['content'] or '' for t in trace if t['role']=='user']
                if not prompts:
                    continue
                prompt=prompts[0]
                issue=re.search(r'<issue_description>\s*(.*?)\s*</issue_description>',prompt,re.S)
                task=issue.group(1).strip() if issue else prompt
                # Source text only, no model-produced paraphrases.
                title=task.splitlines()[0][:180]
                if not safe_text(task):
                    continue
                tool_results={t['tool_call_id']:t['content'] or '' for t in trace if t['role']=='tool'}
                turns=[]
                edits=[]
                for i,t in enumerate(trace):
                    if t['role']!='assistant':
                        continue
                    for call in t.get('tool_calls') or []:
                        fn=call.get('function',{})
                        if fn.get('name')!='str_replace_editor':
                            continue
                        try:
                            args=json.loads(fn.get('arguments','{}'))
                        except (ValueError,TypeError):
                            continue
                        command=args.get('command')
                        result=tool_results.get(call['id'],'')
                        if command not in ('str_replace','create','insert') or not result or re.search(r'\b(?:error|failed|not found|not performed)\b',result,re.I):
                            continue
                        rawpath=args.get('path','')
                        # Relative source paths only; never execute or access them.
                        pathpart=rawpath.split('__unknown/')[-1].removeprefix('/workspace/')
                        if not pathpart or not re.search(r'\.[A-Za-z0-9]+$',pathpart):
                            continue
                        ov=str(args.get('old_str',''))
                        nv=str(args.get('new_str',args.get('file_text','')))
                        # Preserve actual edit text and tool result, with limits
                        # on source SIZE, never replace it with invented prose.
                        if len(ov)+len(nv)>1400:
                            continue
                        delta=list(difflib.ndiff(ov.splitlines(),nv.splitlines()))
                        old_lines=[line[2:].strip() for line in delta if line.startswith('- ') and line[2:].strip()]
                        new_lines=[line[2:].strip() for line in delta if line.startswith('+ ') and line[2:].strip()]
                        old_excerpt=(old_lines[0] if old_lines else ov.strip())[:100]
                        new_excerpt=(new_lines[0] if new_lines else nv.strip())[:100]
                        # Deterministic step-result summary: literal issue title,
                        # first changed lines and first success line. Full source
                        # arguments remain in private per-unit evidence.
                        user=title[:70]+'\nBefore: '+old_excerpt+'\nAfter: '+new_excerpt
                        assistant=result.splitlines()[0][:180]
                        files=[pathpart]
                        turns.extend([{'role':'user','text':user,'files_changed':files},
                                      {'role':'assistant','text':assistant,'files_changed':files}])
                        edits.append({'old_value':ov,'new_value':nv,'file':pathpart,'tool_call_id_sha256':h(call['id']),
                                      'trace_step':i,'result_sha256':h(result),
                                      'old_excerpt':old_excerpt,'new_excerpt':new_excerpt})
                if len(edits)<3:
                    continue
                # Group by repository, including all instances/trajectories.
                us=b.history('coding',key,[{'date':'unknown','project_folder':repo,'turns':turns}],
                             split_id('coding',repo),'coding-repository-'+h(repo)[:16],True)
                if not us:
                    continue
                total+=len(us)
                mapped={u['refs'][0][1]//2:u for u in us}
                for j,new in mapped.items():
                    e=edits[j]
                    new['coding_evidence']=e
                    for i,old in mapped.items():
                        if i>=j:
                            continue
                        oe=edits[i]
                        if (e['file']==oe['file'] and oe['new_excerpt'].strip() and e['new_excerpt'].strip() and
                            oe['new_excerpt'].strip() in e['old_value'] and
                            oe['new_excerpt'].strip() not in e['new_value'] and e['old_value']!=e['new_value']):
                            b.pair(old,new,'newer_value',{'rule':'successful_later_edit_consumes_previous_replacement',
                                'file':e['file'],'old_value':oe['new_excerpt'],'new_value':e['new_excerpt'],
                                'instance_sha256':h(key),'repository_sha256':h(repo),
                                'old_step':oe['trace_step'],'new_step':e['trace_step'],
                                'old_result_sha256':oe['result_sha256'],'new_result_sha256':e['result_sha256']})
                            break
                    else:
                        if j>0 and j-1 in mapped:
                            old=mapped[j-1]
                            b.pair(old,new,'same_task',{'rule':'successful_edits_same_instance_no_superseding_overlap',
                                'instance_sha256':h(key),'repository_sha256':h(repo)})
                    symbols=re.findall(r'\b(?:def|class|function)\s+([A-Za-z_]\w*)',e['new_value'])
                    if symbols and len(us)>=10:
                        symbol=symbols[0]
                        if sum(symbol in x['user'] for x in us)==1:
                            b.recall(new,'Which file was changed when defining '+symbol+'?',e['file'],symbol,
                                     {'rule':'successful_edit_explicit_symbol_and_file','file':e['file'],'symbol':symbol,
                                      'instance_sha256':h(key),'repository_sha256':h(repo)},us)


def wildchat(b):
    # Reuse every surviving pilot label with its original audit/input provenance.
    p_units={u['id']:u for p in (PILOT/'private/histories').glob('*.json') for u in read(p).get('units',[])}
    pilot_saves=[p for p in rows(PILOT/'private/save.jsonl') if p['source']=='wildchat' or
                 (p['source']=='oasst2' and p['language']=='English')]
    # Preserve the pilot split at the full hashed-IP bucket, including heldout.
    pilot_split={}
    for p in (PILOT/'private/histories').glob('*.json'):
        x=read(p)
        if x.get('source')=='wildchat':
            pilot_split[x['group_sha256']]=(x['split'],x['split_group_sha256'])
    known={u['id'] for u in b.units}
    def copy_unit(uid,p,split):
        unit=dict(p_units[uid])
        unit.update(source=p['source'],split=split,domain=p['source'],synthetic=False,
                    language=p['language'],group_sha256=p['split_group_sha256'],exchange_sha256=h(unit['user']+'\0'+unit['assistant']))
        if uid not in known:
            b.units.append(unit)
            known.add(uid)
            b.seen_content[unit['exchange_sha256']]=split
        return unit
    for p in pilot_saves:
        if p['new'] not in p_units or p['existing'] not in p_units:
            continue
        split='wildchat_heldout' if p['split']=='real_heldout' else p['split']
        for uid in (p['existing'],p['new']):
            copy_unit(uid,p,split)
        b.saves.append(p|{'split':split,'synthetic':False,'group_sha256':p['split_group_sha256'],
            'evidence':{'rule':'pilot_independent_audits_preserved','pilot_manifest_sha256':digest(PILOT/'manifest.json'),
                        'original_pair_id':p['pair_id']}})
    for q in rows(PILOT/'private/recall.jsonl'):
        if q['source']!='wildchat' and not (q['source']=='oasst2' and q['language']=='English'):
            continue
        if any(c['unit_id'] not in p_units for c in q['candidates']):
            continue
        split='wildchat_heldout' if q['split']=='real_heldout' else q['split']
        for c in q['candidates']:
            copy_unit(c['unit_id'],q,split)
        answer=next(p_units[c['unit_id']]['user'] for c in q['candidates'] if c['label'])
        b.questions.append(q|{'split':split,'synthetic':False,'group_sha256':q['split_group_sha256'],'answer':answer,
            'evidence':{'rule':'pilot_independent_audits_preserved','pilot_manifest_sha256':digest(PILOT/'manifest.json')}})
    import pyarrow.parquet as pq
    total=0
    for path in sorted((PILOT/'raw').glob('wildchat-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                if total>=1200:
                    return
                if r.get('language') not in ('English','Korean') or r.get('toxic') or r.get('redacted') or not r.get('hashed_ip'):
                    continue
                conv=r['conversation']
                if any(t.get('toxic') or t.get('redacted') for t in conv):
                    continue
                turns=[{'role':t['role'],'text':t['content']} for t in conv if t['role'] in ('user','assistant')]
                # Mine genuine complete short throwaway exchanges. A short user
                # acknowledgement with a substantive assistant reply is rejected.
                if not any(len(t['text'])<=160 and (ACK_EN.fullmatch(t['text'].strip()) or ACK_KO.fullmatch(t['text'].strip())) for t in turns if t['role']=='user'):
                    continue
                ip=r['hashed_ip']
                # Match exact pilot grouping formula if a bucket already exists.
                pg=h('wildchat:'+ip)
                prior=pilot_split.get(pg)
                prior_split=prior[0] if prior else None
                split=('wildchat_heldout' if prior_split=='real_heldout' else prior_split) if prior_split else split_id('wildchat',ip)
                us=b.history('wildchat',r['conversation_hash'],[{'date':str(r['timestamp'])[:10],'turns':turns}],split,'wildchat')
                for u in us:
                    u['group_sha256']=prior[1] if prior else pg
                b.generic(us)
                total+=len(us)


def unrelated(b):
    # Cross-episode/dialogue/instance buckets, same source/language/split.
    pools=defaultdict(list)
    for u in b.units:
        pools[(u['source'],u['language'],u['split'])].append(u)
    for key,us in pools.items():
        rng=random.Random(SEED+int(h(key)[:8],16))
        rng.shuffle(us)
        for at,new in enumerate(us):
            if is_ack(new):
                continue  # throwaway takes priority, even across histories.
            for offset in (17,31,73,127):
                old=us[(at+offset)%len(us)]
                if old['group_sha256']!=new['group_sha256'] and old['history']!=new['history']:
                    b.pair(old,new,'unrelated',{'rule':'distinct_episode_or_dialogue_or_repository_bucket',
                        'old_group_sha256':old['group_sha256'],'new_group_sha256':new['group_sha256']})
                    break


def build(args):
    PRIVATE.mkdir(parents=True,exist_ok=True)
    b=Builder()
    actions={'taskmaster':taskmaster,'aihub':aihub,'coding':coding,'wildchat':wildchat}
    for name in args.sources.split(','):
        actions[name](b)
        print(json.dumps({'source_done':name,'units':len(b.units),'save_pairs':len(b.saves),'recall':len(b.questions)}),flush=True)
    unrelated(b)
    # Stable pair dedup; an ambiguous conflict is dropped entirely.
    pairs=defaultdict(list)
    for p in b.saves:
        pairs[(p['new'],p['existing'])].append(p)
    saves=[ps[0] for ps in pairs.values() if len({p['label'] for p in ps})==1]
    # Keep local source units so every retained evidence span is independently checkable.
    jsonl(PRIVATE/'units.jsonl',b.units)
    jsonl(PRIVATE/'save-candidates.jsonl',saves)
    jsonl(PRIVATE/'recall-candidates.jsonl',b.questions)
    counts=lambda rs,key:dict(Counter('/'.join(str(r.get(k)) for k in key) for r in rs))
    write(OUT/'structural-candidates.json',{'complete':True,'seed':SEED,'raw_text_in_git':False,
        'script_sha256':digest(Path(__file__)),'unit_builder_sha256':digest(HERE/'librarian_units.py'),
        'preparation':'round4b-files-first-head-and-tail-v1','max_tokens':128,
        'unit_counts':counts(b.units,('source','split','language')),
        'save_counts':counts(saves,('source','split','language','label')),
        'recall_counts':counts(b.questions,('source','split','language')),
        'rejections':dict(b.stats),'files':{n:digest(PRIVATE/(n+'.jsonl')) for n in ('units','save-candidates','recall-candidates')}})


if __name__=='__main__':
    lower()
    p=argparse.ArgumentParser()
    p.add_argument('--sources',default='aihub,taskmaster,coding,wildchat')
    args=p.parse_args()
    build(args)
