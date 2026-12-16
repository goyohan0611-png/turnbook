"""Round4b recovery: mine source structure, keep all text local and split groups.

AI Hub is processed only in this Python process. Public reports contain counts,
hashes and rule names; no source utterances, spans, summaries or paths with text.
Existing heldouts are immutable. Coding traces remain marked agent generated.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import time

from librarian_round4b_data import (OUT, PRIVATE, PILOT, HERE, LABELS, SEED,
    h, read, rows, jsonl, prepare, safe_text, is_ack)
from librarian_round4b_extract import DEST, lower, write
from librarian_round4b_sources import digest
from librarian_round4b_refine import canonical, TERMS
from librarian_units import build_units, prepared_pair
from librarian_units import FILE
from librarian_units_data import tokenizer

EN_ACK = re.compile(r"^(?:(?:hi|hello|hey|thanks|thank you(?: so much| very much| for (?:your |the )?help)?|many thanks|you're welcome|you are welcome|welcome|bye|goodbye|see you(?: later)?|have a (?:good|nice|great) (?:day|evening|night)|ok|okay|sure|great|perfect|alright|all right|no problem|my pleasure|yes|yep|yeah|no|please|done|cool|good|thank you assistant|anything else|that's all|that is all|no thanks|no thank you|no problem at all|happy to help)[\s!.,?…:;\-]*)+$", re.I)
KO_ACK = re.compile(r'^(?:(?:안녕(?:하세요|히 계세요|히 가세요)?|감사(?:합니다|해요|드립니다)?|고마(?:워요|워|웠어|웠어요)|고맙습니다|천만에요|별말씀을요|네|넵|예|응|알겠습니다|알겠어요|좋아요|수고하세요|수고하셨습니다|잘 자|잘자|잘 가|잘가|반가워요|반갑습니다|그래|그래요|오케이|오케|ㅋㅋ|ㅎㅎ)[\s!.,?…~ㅋㅎ\-]*)+$')
CUE_EN = re.compile(r'\b(?:actually|instead|change|make (?:that|it)|rather|correction|switch|replace|sorry|I meant|not .{0,30}but)\b',re.I)
CUE_KO = re.compile(r'아니|정정|수정|바꿔|바꾸|변경|말고|대신|잘못|실수')
NUMBER = re.compile(r'(?<![\w.])\d+(?:[.:/-]\d+)*(?:\s*(?:am|pm|seconds?|minutes?|hours?|days?|people|persons?|tickets?|시간|개월|글자|문장|문단|시|분|초|명|개|원|월|일|년|번|층|자|줄))?', re.I)
NAMED_NUMBER=re.compile(r'(?<![A-Za-z0-9_.])(?P<value>\d+(?:\.\d+)?)\s*[-–]?\s*(?P<slot>characters?|sentences?|paragraphs?|minutes?|seconds?|tickets?|persons?|people|hours?|words?|days?|글자|문장|문단|시간|개월|초|분|시|명|개|원|월|일|년|번|층|자|줄)(?![A-Za-z])|\b(?P<key>port|timeout|word count|character limit)\s*(?:is|of|to|at|=|:)?\s*(?P<val>\d+(?:\.\d+)?)',re.I)
COURTESY_PHRASES=(
    'hi','hello','hey','thanks','thank you','thank you so much','thank you very much','many thanks',
    "you're welcome",'you are welcome','welcome','bye','goodbye','see you','see you later',
    'ok','okay','yes','yep','yeah','no','sure','great','perfect','alright','all right','no problem','my pleasure',
    'happy to help','glad to help',"I'm happy to help","I'm glad I could help",'happy to assist',
    'have a good day','have a nice day','have a great day','have a good night','have a nice evening',
    'how can I help you','how can I help you today','how may I help you','how may I assist you',
    'what can I do for you','is there anything else I can help you with',
    'let me know if you need any help','let me know if you need anything else',
    'if you have any other questions feel free to ask','if you need anything else feel free to ask',
    'feel free to ask','feel free to ask any questions','thank you for your help',
    'try again','please try again','regenerate','please regenerate','again',
    "I'm sorry I cannot assist with that request","I'm sorry but I can't help with that request",
    '안녕','안녕하세요','안녕히 계세요','안녕히 가세요','감사합니다','감사해요','감사해','감사드립니다',
    '고마워','고마워요','고맙습니다','천만에요','별말씀을요','네','넵','예','응','아','그럼','그래','그래요',
    '알겠습니다','알겠어요','좋아요','수고하세요','수고하셨습니다','잘 자','잘 자요','잘 가','잘 가요',
    '반가워요','반갑습니다','오케이','오케','ㅋㅋ','ㅎㅎ','또 만나요','다음에 만나요',
    '좋은 하루 보내세요','좋은 하루 되세요','좋은 밤 되세요','편안한 밤 되세요',
    '무엇을 도와드릴까요','어떻게 도와드릴까요','도움이 되어 기쁩니다','도움이 되었다니 기쁩니다',
    '언제든지 물어보세요','언제든지 질문해 주세요','언제든지 도움이 필요하면 말씀해 주세요',
    '언제든지 도움이 필요하시면 말씀해 주세요','도움이 필요하면 언제든지 말씀해 주세요',
    '다른 질문이 있으면 언제든지 물어보세요','궁금한 점이 있으면 언제든지 물어보세요',
    '더 궁금한 점이 있으시면 언제든지 질문해 주세요','더 필요한 것이 있다면 알려주세요',
    '언제든지 도와드릴게요','죄송하지만 그 요청에는 응할 수 없습니다',
)
COURTESY_PHRASES+=('please','done','cool','good','thank you assistant','anything else',"that's all",'that is all',
    'no thanks','no thank you','no problem at all','thank you for help','thank you for the help',
    '고마웠어','고마웠어요')
COURTESY_PHRASES+=tuple('have a '+adjective+' '+period for adjective in ('good','nice','great') for period in ('day','evening','night'))
COURTESY_WORDS=defaultdict(list)
for phrase in COURTESY_PHRASES:
    word=''.join(c.casefold() for c in phrase if c.isalnum())
    if word and word not in COURTESY_WORDS[word[0]]:COURTESY_WORDS[word[0]].append(word)
TASK_REFERENCE=re.compile(r'\b(?:that|this|the above|previous)\s+(?:code|function|class|file|project)\b|\bcontinue\s+(?:the|with|from)\b|위(?:의)?\s*코드|그\s*코드|이\s*코드|(?:이|그|해당)\s*(?:함수|클래스|파일|프로젝트)|앞서\s*(?:작성|만든)|이어서',re.I)


def artifacts(unit):
    text=unit['user']+'\n'+unit['assistant']
    names={m.group().replace('\\','/').rsplit('/',1)[-1] for m in FILE.finditer(text)}
    for a,b in re.findall(r'\b(?:def|function)\s+([A-Za-z_]\w{3,})\s*\(|\bclass\s+([A-Za-z_]\w{3,})\s*[:({]',text):
        names.add(a or b)
    return names


def courtesy_text(text):
    # Remove punctuation/emoji, retaining every letter and digit. Content-bearing
    # words or numbers cannot disappear into a broad greeting regular expression.
    if len(text)>180:return False
    compact=''.join(c.casefold() for c in text if c.isalnum())
    if not compact:return True
    # A regex combining repeated acknowledgements and optional laughter can
    # backtrack exponentially on a long laugh followed by a substantive word.
    # Closed-lexicon word break visits each position once, retaining all content.
    pending=[0];visited={0}
    while pending:
        start=pending.pop()
        if start==len(compact):return True
        ends=[start+len(word) for word in COURTESY_WORDS.get(compact[start],()) if compact.startswith(word,start)]
        if start and compact[start] in 'ㅋㅎ':ends.append(start+1)
        for end in ends:
            if end not in visited:visited.add(end);pending.append(end)
    return False


def slot_name(match):
    key=(match['slot'] or match['key']).casefold()
    key={'persons':'people','person':'people','자':'글자','word count':'word','character limit':'character'}.get(key,key)
    return key[:-1] if key.endswith('s') and key!='people' else key


def numeric_template(text):
    rendered=NAMED_NUMBER.sub(lambda m:' SLOT '+slot_name(m)+' ',text.casefold())
    return re.sub(r'\s+',' ',re.sub(r'[^\w ]',' ',rendered)).strip()


def named_numbers(text):
    slots=defaultdict(set)
    for m in NAMED_NUMBER.finditer(text):
        key=slot_name(m)
        slots[key].add(m['value'] or m['val'])
    return slots


def courtesy(u):
    return (max(len(u['user']),len(u['assistant'])) <= 180 and
        courtesy_text(u['user']) and courtesy_text(u['assistant']))


def archive():
    target=PRIVATE/'recovery-before-relation-mining'
    if target.exists():
        return
    import psutil
    marker=HERE.parent/'.turnbook-handoff/training-running'
    old=read(marker) if marker.exists() else None
    if old and psutil.pid_exists(old['pid']):
        raise RuntimeError('PREVIOUS_TRAINER_PID_STILL_EXISTS_DO_NOT_RECOVER')
    target.mkdir(parents=True)
    for p in OUT.glob('*.json'):
        shutil.copyfile(p,target/p.name)
    for name in ('units','save','recall','save-candidates','recall-candidates'):
        shutil.copyfile(PRIVATE/(name+'.jsonl'),target/(name+'.jsonl'))
    if marker.exists():
        marker.unlink()
    write(OUT/'recovery-mining.json',{'previous_pipeline':read(OUT/'pipeline-state.json'),
        'previous_train_complete':read(OUT/'train.json')['complete'],
        'previous_trainer_pid':old['pid'] if old else None,'previous_pid_absent':True,
        'resume_supported':False,'clean_restart_reason':'data and selection change; no optimizer or step checkpoint saved',
        'archive_relative_path':str(target.relative_to(OUT)), 'at':time.time()})
    write(OUT/'pipeline-state.json',{'status':'recovering_data','at':time.time()})


class Miner:
    def __init__(self):
        archive()
        self.tok=tokenizer(); self.tok.enable_truncation(128)
        base=PRIVATE/'recovery-before-relation-mining'
        self.units={u['id']:u for u in rows(base/'units.jsonl')}
        self.original_pairs=rows(base/'save.jsonl')
        self.original_q=rows(base/'recall.jsonl')
        self.groups={}
        self.history_groups={}
        for u in self.units.values():
            self.groups[(u['source'],u['group_sha256'])]=u['split']
            self.history_groups[u['history']]=u['group_sha256']
        # Existing raw WildChat lineage includes coarser pilot components.
        self.raw_wild_groups={}
        for p in (PILOT/'private/histories').glob('*.json'):
            obj=read(p)
            if obj.get('source')=='wildchat':
                for g in obj.get('cross_group_sha256') or [obj['group_sha256']]:
                    self.raw_wild_groups[g]=obj['split_group_sha256']
        for u in self.units.values():
            g=u.get('wildchat_evidence',{}).get('original_group_sha256')
            if g:self.raw_wild_groups[g]=u['group_sha256']
        # Move whole train groups by hash; old heldouts never enter selection.
        coding_domains={u['group_sha256']:u['domain'] for u in self.units.values() if u['source']=='coding'}
        for key,split in list(self.groups.items()):
            partition=coding_domains[key[1]] if key[0]=='coding' else key[1]
            if split=='train' and int(h('relation-selection:'+key[0]+':'+partition)[:8],16)%8==0:
                self.groups[key]='selection_dev'
        for u in self.units.values():
            u['split']=self.groups[(u['source'],u['group_sha256'])]
        self.signatures=defaultdict(set)
        for u in self.units.values():self.signatures[u['exchange_sha256']].add(u['split'])
        self.newpairs={};self.stats=Counter();self.cell_counts=Counter()
        self.korean_cell_counts=Counter()
        self.repo_groups={u['domain']:u['group_sha256'] for u in self.units.values() if u['source']=='coding'}
        self.completed=[]
        self.progress_state={}
        self.pending_courtesy_counts=Counter()
        cache=PRIVATE/'relation-mining-checkpoint.json'
        if cache.exists():
            state=read(cache)
            self.units={u['id']:u for u in state.get('units',[]) or rows(PRIVATE/'mined-units.jsonl')}
            self.newpairs={p['pair_id']:p for p in state.get('new_pairs',[]) or rows(PRIVATE/'mined-pairs.jsonl')}
            self.groups={(a,b):s for a,b,s in state['groups']}
            self.stats=Counter(state['stats']);self.completed=state['completed']
            self.progress_state=state.get('progress_state',{})
            self.cell_counts=Counter((p['source'],p['label'],p['split']) for p in self.newpairs.values())
            self.korean_cell_counts=Counter((p['source'],p['label'],p['split']) for p in self.newpairs.values() if p['language']!='English')
            self.signatures=defaultdict(set)
            for u in self.units.values():self.signatures[u['exchange_sha256']].add(u['split'])
            self.pending_courtesy_counts=Counter((u['source'],u['split'],'English' if u['language']=='English' else 'Korean')
                for u in self.units.values() if u.get('pending_first_courtesy'))

    def checkpoint(self,source,complete=True):
        if complete and source not in self.completed:self.completed.append(source)
        value={'groups':[[a,b,s] for (a,b),s in self.groups.items()],
            'stats':dict(self.stats),'completed':self.completed,'progress_state':self.progress_state,
            'units':list(self.units.values()),'new_pairs':list(self.newpairs.values())}
        temp=PRIVATE/'relation-mining-checkpoint.tmp'
        with temp.open('w',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False)
        temp.replace(PRIVATE/'relation-mining-checkpoint.json')

    def split(self,source,group):
        key=(source,group)
        if key not in self.groups:
            k=int(h('relation-split:'+source+':'+group)[:8],16)%20
            self.groups[key]=source.split('_')[0]+'_heldout' if k<2 else 'selection_dev' if k<5 else 'train'
        return self.groups[key]

    def history(self,source,key,sessions,group=None,domain=None,synthetic=False):
        hid=source+'-'+h(key)[:24]
        group=self.history_groups.get(hid,group or h(source+':'+str(key)))
        split=self.split(source,group)
        us,_=build_units({'sessions':sessions},hid)
        for u in us:
            if u['id'] in self.units:
                yield self.units[u['id']]
                continue
            if not safe_text(u['user']) or not safe_text(u['assistant']):
                self.stats[source+'/unsafe_exchange']+=1;continue
            sig=h(u['user']+'\0'+u['assistant'])
            if self.signatures.get(sig,set())-{split}:
                self.stats[source+'/cross_split_duplicate_excluded']+=1;continue
            u.update(source=source,split=split,domain=domain or source,synthetic=synthetic,
                language='English' if not re.search('[가-힣ㄱ-ㅎㅏ-ㅣ]',u['user']) else
                'Korean with English technical terms' if TERMS.search(u['user']+' '+u['assistant']) else 'Korean',
                group_sha256=group,exchange_sha256=sig)
            if source=='wildchat':u['wildchat_evidence']={'original_group_sha256':h('wildchat:'+str(key))}
            yield u

    def register(self,u):
        if u['id'] not in self.units:
            u['prepared_text']=prepare(u,self.tok,96)
            u['prepared_save_text']=prepare(u,self.tok,62)
            self.units[u['id']]=u
            self.signatures[u['exchange_sha256']].add(u['split'])

    def pair(self,old,new,label,evidence):
        if old['split']!=new['split'] or old['id']==new['id']:return
        if not new['source'].startswith('aihub') and any(len(u['user'])+len(u['assistant'])>6000 for u in (old,new)):
            self.stats[new['source']+'/whole_exchange_audit_length_budget']+=1;return
        if self.signatures.get(old['exchange_sha256'],set())-{old['split']} or self.signatures.get(new['exchange_sha256'],set())-{new['split']}:return
        cell=(new['source'],label,new['split'])
        cap=2300 if new['split']=='train' else 160
        korean_wild=new['source']=='wildchat' and new['language']!='English'
        if (self.korean_cell_counts[cell] if korean_wild else self.cell_counts[cell])>=cap:return
        self.register(old);self.register(new)
        a,b=prepared_pair(new['prepared_save_text'],old['prepared_save_text'],self.tok)
        if label=='newer_value' and not (evidence['old_value'].casefold() in b.casefold() and evidence['new_value'].casefold() in a.casefold()):
            self.stats[new['source']+'/newer_value_input_loss']+=1;return
        if label=='same_task' and evidence.get('anchor') and not all(evidence['anchor'].casefold() in t.casefold() for t in (a,b)):return
        pid=h(old['id']+'\0'+new['id']+'\0'+label)
        if pid in self.newpairs:return
        self.newpairs[pid]={k:new[k] for k in ('source','split','domain','language','synthetic','group_sha256')}|{
            'pair_id':pid,'new':new['id'],'existing':old['id'],'first':a,'second':b,'label':label,
            'input_sufficient':True,'evidence':evidence|{'mining_version':'structural-recovery-v1'}}
        self.cell_counts[cell]+=1
        self.korean_cell_counts[cell]+=new['language']!='English'

    def generic(self,us,source):
        if us and courtesy(us[0]):
            first=us[0];key=(source,first['split'],'English' if first['language']=='English' else 'Korean')
            cap=2300 if first['split']=='train' else 160
            if self.pending_courtesy_counts[key]<cap and not first.get('pending_first_courtesy'):
                self.register(first);first['pending_first_courtesy']=True
                self.pending_courtesy_counts[key]+=1
        for old,new in zip(us,us[1:]):
            if courtesy(new):self.pair(old,new,'throwaway',{'rule':'whole_exchange_closed_courtesy'})

    def taskmaster(self):
        for path in sorted((OUT/'raw/taskmaster').glob('*.json')):
            for row in read(path):
                key=row['conversation_id']; turns=row['utterances']
                us=list(self.history('taskmaster',key,[{'date':'unknown','turns':[
                    {'role':t['speaker'].lower(),'text':t['text']} for t in turns]}],domain='taskmaster-order-booking'))
                self.generic(us,'taskmaster')
                byturn={u['refs'][0][1]:u for u in us}; prior={}
                for i,t in enumerate(turns):
                    if t['speaker']!='USER' or i not in byturn:continue
                    unit=byturn[i];slots=defaultdict(set)
                    for seg in t.get('segments',[]):
                        if seg.get('text','') not in t['text']:continue
                        for ann in seg.get('annotations',[]):
                            name=ann['name']
                            if not name.endswith('.reject'):slots[name.removesuffix('.accept')].add(seg['text'].strip())
                    for slot,vs in slots.items():
                        if len(vs)!=1 or not re.search(r'(?:time|date|count|num|number|location|destination|origin|address|name\.restaurant|name\.store|size|seating)',slot):continue
                        v=next(iter(vs)); old=prior.get(slot)
                        if len(v)<1 or len(v)>55:continue
                        if old and old[0]['id']!=unit['id']:
                            ou,ov=old
                            if canonical(ov)!=canonical(v) and CUE_EN.search(unit['user']) and not re.search(r'\b(?:if|maybe|what about|how about|how much|additional|add another)\b',unit['user'],re.I):
                                if not any(re.search(r'\b'+re.escape(x)+r'\b',unit['user'],re.I) for x in ('or','versus')):
                                    self.pair(ou,unit,'newer_value',{'rule':'same_dialogue_annotated_slot_explicit_replacement',
                                        'slot':slot,'old_value':ov,'new_value':v,'dialogue_sha256':h(key),'old_turn':ou['refs'][0][1],'new_turn':i})
                            elif canonical(ov)==canonical(v) and not courtesy(unit):
                                self.pair(ou,unit,'same_task',{'rule':'same_dialogue_unchanged_annotated_slot','slot':slot,'anchor':v})
                        prior[slot]=(unit,v)
                self.stats['taskmaster/dialogues_scanned']+=1
        self.progress('taskmaster')

    def aihub(self):
        selected_topics=set(read(OUT/'aihub-topic-isolation.json')['validation_topic_ids_sha256'])
        seen=set(self.progress_state.get('aihub_seen_episodes',[]))
        done=set(self.progress_state.get('aihub_files',[]))
        for kind in ('daily','tech'):
            for fold in ('validation','training'):
                for path in sorted((DEST/kind/fold).glob('*.json')):
                    if path.name in done:continue
                    if len(done)%5000==0 and done:
                        self.progress_state.update(aihub_files=sorted(done),aihub_seen_episodes=sorted(seen))
                        self.checkpoint('aihub',False);self.progress('aihub')
                    done.add(path.name)
                    self.stats['aihub/files_scanned']+=1
                    obj=json.loads(path.read_text(encoding='utf-8-sig'))
                    ti=obj.get('topicInfo',{});topic=kind+':'+str(ti.get('smallCategory') or ti.get('mediumCategory') or ti.get('topicID',''))
                    if (fold=='validation') != (h(topic) in selected_topics):continue
                    key=obj.get('multisessionInfo',{}).get('multisessionID')
                    if not key or key in seen:continue
                    seen.add(key);source='aihub_'+kind
                    group=h(source+':'+str(key))
                    if fold=='validation':self.groups[(source,group)]='selection_dev'
                    ss=sorted(obj.get('sessionInfo',[]),key=lambda s:int(re.sub(r'\D','',str(s.get('nthSession','0'))) or 0))
                    sessions=[{'date':'unknown','turns':[{'role':'user' if t['speaker']=='speaker1' else 'assistant','text':t['utterance']}
                        for t in s.get('dialog',[]) if t.get('speaker') in ('speaker1','speaker2')]} for s in ss]
                    # Avoid preparing every ordinary conversation when its
                    # continuation cell is already full. Read source locally;
                    # only candidate histories are materialized as units.
                    us=list(self.history(source,key,sessions,domain='aihub-topic-'+h(topic)[:16]))
                    self.generic(us,source)
                    for at,new in enumerate(us):
                        if not CUE_KO.search(new['user']):continue
                        # Same session and same speaker; explicit rejected old value,
                        # chosen new value, and actual earlier occurrence.
                        patterns=(r'(?P<old>\d+(?:[.:/-]\d+)*(?:\s*(?:시간|개월|분|초|시|명|개|원|월|일|년|번|층))?)(?:이|가)?\s*(?:아니라|말고|대신)\s*(?P<new>\d+(?:[.:/-]\d+)*(?:\s*(?:시간|개월|분|초|시|명|개|원|월|일|년|번|층))?)',
                            r'(?P<old>[가-힣A-Za-z]{2,14})(?:이|가)\s*아니라\s*(?P<new>[가-힣A-Za-z]{2,14})(?:으로|로)')
                        for pat in patterns:
                            for m in re.finditer(pat,new['user']):
                                ov,nv=m.group('old','new')
                                if ov==nv or re.search(r'만약|예를|가정|어때|어떨|싶은데',new['user']):continue
                                prior=[u for u in us[:at] if u['refs'][0][0]==new['refs'][0][0] and ov in u['user']]
                                if prior:self.pair(prior[-1],new,'newer_value',{'rule':'same_session_same_speaker_literal_correction',
                                    'old_value':ov,'new_value':nv,'episode_sha256':h(key),'source_file_sha256':digest(path)})
                        # A later correction need not repeat the rejected value.
                        # Require one scalar with the same explicit unit and an
                        # actual prior utterance by the same speaker/session.
                        scalar=re.compile(r'(?P<value>\d+(?:[.:/-]\d+)*\s*(?P<unit>시간|개월|분|초|시|명|개|원|월|일|년|번|층))')
                        nv_matches=list(scalar.finditer(new['user']))
                        if (len(nv_matches)==1 and re.search(r'정정|수정|바꿔|바꾸|변경|잘못|실수|아니[,.!\s]',new['user'])
                            and not re.search(r'만약|예를|가정|어때|어떨|싶은데|할까|할까요',new['user'])):
                            nm=nv_matches[0];nv=nm.group('value');unit=nm.group('unit')
                            for old in reversed(us[max(0,at-5):at]):
                                if old['refs'][0][0]!=new['refs'][0][0]:continue
                                oms=[m for m in scalar.finditer(old['user']) if m.group('unit')==unit]
                                if len(oms)!=1:continue
                                ov=oms[0].group('value')
                                if canonical(ov)!=canonical(nv):
                                    self.pair(old,new,'newer_value',{'rule':'same_session_same_speaker_explicit_scalar_correction',
                                        'old_value':ov,'new_value':nv,'attribute_unit':unit,
                                        'episode_sha256':h(key),'source_file_sha256':digest(path)})
                                break
                    # Explicit linked continuation also supplies sparse Korean dev.
                    for old,new in zip(us,us[1:]):
                        if old['refs'][0][0]!=new['refs'][0][0] or courtesy(new) or CUE_KO.search(new['user']):continue
                        words=set(re.findall(r'[가-힣]{3,12}|[A-Za-z][A-Za-z0-9_]{2,20}',old['user'])) & set(re.findall(r'[가-힣]{3,12}|[A-Za-z][A-Za-z0-9_]{2,20}',new['user']))
                        words-={'그렇구나','그렇군요','그러니까','그런데','하지만','그리고','아니면','그래서','있어요','같아요','때문에','생각해','어떻게','정말로','감사합니다'}
                        if words and re.search(r'그럼|그래서|말한|그거|그것|그런|이어서|계속|방법|이유',new['user']):
                            anchor=sorted(words,key=lambda s:(-len(s),s))[0]
                            self.pair(old,new,'same_task',{'rule':'same_session_adjacent_explicit_continuation_shared_anchor','anchor':anchor,'episode_sha256':h(key)})
                    self.stats[source+'/episodes_scanned']+=1
                    if len(seen)%5000==0:self.progress('aihub')
        self.progress('aihub')
        self.progress_state.update(aihub_files=sorted(done),aihub_seen_episodes=sorted(seen))

    def coding(self):
        import pyarrow.parquet as pq
        from librarian_round4b_refresh import declarations
        seen=set(self.progress_state.get('coding_seen_trajectories',[]))
        for path in sorted((OUT/'raw/coding').glob('*.parquet')):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8,use_threads=False):
                for row in batch.to_pylist():
                    key=row['trajectory_id']
                    if key in seen:continue
                    seen.add(key);trace=row['trajectory'];repo=row['repo']
                    group=h('coding:'+repo)
                    # Existing repository split must be inherited exactly.
                    group=self.repo_groups.get(repo,group)
                    messages=[{'role':t['role'],'text':t.get('content') or ''} for t in trace if t['role'] in ('user','assistant')]
                    if any(courtesy({'user':messages[i]['text'],'assistant':messages[i+1]['text']})
                           for i in range(len(messages)-1) if messages[i]['role']=='user' and messages[i+1]['role']=='assistant'):
                        conversational=list(self.history('coding','conversation:'+key,
                            [{'date':'unknown','project_folder':repo,'turns':messages}],group,repo,True))
                        self.generic(conversational,'coding')
                    self.stats['coding/courtesy_trace_checks']+=1
                    results={t['tool_call_id']:t.get('content') or '' for t in trace if t['role']=='tool'}
                    edits=[]
                    for step,t in enumerate(trace):
                        if t['role']!='assistant':continue
                        for call in t.get('tool_calls') or []:
                            fn=call.get('function',{})
                            if fn.get('name')!='str_replace_editor':continue
                            try:a=json.loads(fn.get('arguments','{}'))
                            except (TypeError,ValueError):continue
                            result=results.get(call['id'],'')
                            if a.get('command')!='str_replace' or not result or re.search(r'\b(?:error|failed|not found|not performed)\b',result,re.I):continue
                            ov,nv=a.get('old_str',''),a.get('new_str','');file=a.get('path','').removeprefix('/workspace/')
                            if not file or not ov or not nv or ov==nv or len(ov)+len(nv)>12000:continue
                            # Require one exact changed line and a changed scalar literal
                            # or config assignment in that same file and symbol.
                            d=list(difflib.ndiff(ov.splitlines(),nv.splitlines()))
                            before=[x[2:].strip() for x in d if x.startswith('- ') and x[2:].strip()]
                            after=[x[2:].strip() for x in d if x.startswith('+ ') and x[2:].strip()]
                            if len(before)!=1 or len(after)!=1 or max(len(before[0]),len(after[0]))>100:continue
                            oldline,newline=before[0],after[0]
                            try:
                                old_ast=ast.dump(ast.parse(oldline),include_attributes=False)
                                new_ast=ast.dump(ast.parse(newline),include_attributes=False)
                                if old_ast==new_ast:continue  # comments/formatting
                            except (SyntaxError,ValueError):
                                pass  # non-Python config can still be a scalar edit
                            def template(s):return re.sub(r'''(?:"[^"\n]*"|'[^'\n]*'|\b\d+(?:\.\d+)?\b|\bTrue\b|\bFalse\b)''','<VALUE>',s)
                            if template(oldline)!=template(newline) or template(oldline)==oldline:continue
                            literal=re.compile(r'''(?:"[^"\n]*"|'[^'\n]*'|\b\d+(?:\.\d+)?\b|\bTrue\b|\bFalse\b)''')
                            old_literals=literal.findall(oldline);new_literals=literal.findall(newline)
                            if len(old_literals)!=len(new_literals):continue
                            changed_literals=[(i,a,b) for i,(a,b) in enumerate(zip(old_literals,new_literals)) if a!=b]
                            if len(changed_literals)!=1 or max(map(len,changed_literals[0][1:]))>60:continue
                            scalar_index,old_scalar,new_scalar=changed_literals[0]
                            try:
                                ov_literal,nv_literal=ast.literal_eval(old_scalar),ast.literal_eval(new_scalar)
                                if type(ov_literal)==type(nv_literal) and ov_literal==nv_literal:continue
                            except (ValueError,SyntaxError):pass
                            old_decls,new_decls=declarations(ov),declarations(nv)
                            changed=[]
                            if old_decls is not None and new_decls is not None:
                                changed=[name for name,v in new_decls.items() if name in old_decls and v['ast']!=old_decls[name]['ast']]
                                changed=[name for name in changed if not any(other.startswith(name+'.') for other in changed)]
                            assign=re.match(r'(?:self\.)?([A-Za-z_]\w*)\s*=',oldline)
                            config=re.match(r'''(?:"([^"\n]+)"|'([^'\n]+)'|([A-Za-z_][\w.-]*))\s*[:=]''',oldline)
                            sym=changed[0] if len(changed)==1 else assign.group(1) if not changed and assign else next((v for v in config.groups() if v),None) if not changed and config else None
                            if not sym:continue
                            edits.append({'file':file,'symbol':sym,'old_value':ov,'new_value':nv,'oldline':oldline,'newline':newline,
                                'old_scalar':old_scalar,'new_scalar':new_scalar,'scalar_index':scalar_index,
                                'step':step,'result':result.splitlines()[0][:140],'call_sha256':h(call['id'])})
                    for j,e in enumerate(edits):
                        prior=[x for x in edits[:j] if x['file']==e['file'] and x['symbol']==e['symbol'] and
                            x['step']<e['step'] and x['scalar_index']==e['scalar_index'] and
                            x['new_scalar']==e['old_scalar'] and x['newline'] in e['old_value'] and x['newline'] not in e['new_value']]
                        if not prior:continue
                        old=prior[-1]
                        def make(x):
                            session={'date':'unknown','project_folder':repo,'turns':[{'role':'user','text':'Before: '+x['old_scalar']+'\nAfter: '+x['new_scalar']+'\n'+x['newline'],'files_changed':[x['file']]},
                                {'role':'assistant','text':x['result'],'files_changed':[x['file']]}]}
                            u=next(self.history('coding','scalar:'+key+':'+x['call_sha256'],[session],group,repo,True),None)
                            if u:
                                u['history']='coding-scalar-'+h(key)[:24];u['refs']=[[0,x['step']*2],[0,x['step']*2+1]]
                                u['header']['symbols_changed']=[{'name':x['symbol'],'kind':'literal_or_config'}]
                                u['coding_evidence']={k:v for k,v in x.items() if k!='result'}
                            return u
                        ou,nu=make(old),make(e)
                        if ou and nu:self.pair(ou,nu,'newer_value',{'rule':'successful_repeated_edit_same_file_symbol_changed_literal',
                            'file':e['file'],'symbol':e['symbol'],'old_value':old['new_scalar'],'new_value':e['new_scalar'],
                            'input_representation':'source scalar before/after plus exact changed line; question and relation independent',
                            'old_step':old['step'],'new_step':e['step'],'trajectory_sha256':h(key),'repository_sha256':h(repo)})
                    self.stats['coding/trajectories_scanned']+=1
                    if len(seen)%1000==0:
                        self.progress_state['coding_seen_trajectories']=sorted(seen)
                        self.checkpoint('coding',False);self.progress('coding')
        self.progress('coding')

    def wildchat(self):
        import pyarrow.parquet as pq
        files={p.name:p for root in (PILOT/'raw',OUT/'raw/wildchat') for p in root.glob('wildchat-*.parquet')}
        done=set(self.progress_state.get('wildchat_shards',[]))
        for num,path in enumerate(sorted(files.values())):
            if path.name in done:continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32,
                columns=['conversation','language','conversation_hash','timestamp','hashed_ip','toxic','redacted'],use_threads=False):
                for row in batch.to_pylist():
                    if row.get('toxic') or row.get('redacted') or not row.get('hashed_ip'):continue
                    conv=row['conversation']
                    if row.get('language') not in ('English','Korean') and not any(t['role']=='user' and t.get('language')=='Korean' for t in conv):
                        self.stats['wildchat/non_target_language_conversations']+=1;continue
                    if any(t.get('toxic') or t.get('redacted') for t in conv):continue
                    if not any((t['role']=='user' and (CUE_EN.search(t['content']) or CUE_KO.search(t['content']) or TASK_REFERENCE.search(t['content']) or NAMED_NUMBER.search(t['content']) or courtesy_text(t['content']))) for t in conv):continue
                    ip=h('wildchat:'+row['hashed_ip']);group=self.raw_wild_groups.get(ip,ip)
                    source_turns=[t for t in conv if t['role'] in ('user','assistant')]
                    us=list(self.history('wildchat',row['conversation_hash'],[{'date':str(row['timestamp'])[:10],
                        'turns':[{'role':t['role'],'text':t['content']} for t in source_turns]}],group))
                    before_language_filter=len(us)
                    us=[u for u in us if (source_turns[u['refs'][0][1]].get('language') or row.get('language')) in ('English','Korean') or re.search('[가-힣ㄱ-ㅎㅏ-ㅣ]',u['user'])]
                    self.stats['wildchat/non_target_language_exchanges']+=before_language_filter-len(us)
                    for u in us:u['wildchat_evidence']={'original_group_sha256':ip}
                    self.generic(us,'wildchat')
                    for at,new in enumerate(us):
                        text=new['user']
                        if len(text)>550:continue
                        change_cue=bool(CUE_EN.search(text) or CUE_KO.search(text))
                        additive_or_explanatory=bool(re.search(r'\b(?:add|extend|include|explain|document|test)\b|추가|확장|설명|주석|테스트|이어서|계속',text,re.I))
                        if not change_cue and additive_or_explanatory and TASK_REFERENCE.search(text) and not re.search(r'\d',text) and len(text)+len(new['assistant'])<=6000:
                            anchors=artifacts(new)
                            for old in reversed(us[max(0,at-4):at]):
                                if len(old['user'])+len(old['assistant'])>6000:continue
                                shared=anchors & artifacts(old)
                                if shared:
                                    anchor=sorted(shared,key=lambda s:(-len(s),s))[0]
                                    self.pair(old,new,'same_task',{'rule':'explicit_code_coreference_same_literal_file_or_declared_symbol',
                                        'anchor':anchor,'conversation_sha256':h(row['conversation_hash'])})
                                    break
                        if not change_cue and not NAMED_NUMBER.search(text):continue
                        if re.search(r'\b(?:example|suppose|imagine|if|additional|also|add another)\b|만약|예를|추가',text,re.I):continue
                        # Match each named numeric attribute independently. A
                        # request may contain a date, count and timeout together;
                        # other numbers do not erase a clear changed constraint.
                        for slot,values in named_numbers(text).items():
                            if len(values)!=1:continue
                            nv=next(iter(values))
                            for old in reversed(us[max(0,at-5):at]):
                                if not change_cue and numeric_template(old['user'])!=numeric_template(text):continue
                                if re.search(r'\b(?:or|maybe|perhaps|what about|how about)\b|아니면|만약',old['user'],re.I):continue
                                previous=named_numbers(old['user']).get(slot,set())
                                if len(previous)!=1:continue
                                ov=next(iter(previous))
                                if float(ov)!=float(nv):
                                    self.pair(old,new,'newer_value',{'rule':'same_conversation_named_numeric_constraint_replacement' if change_cue else 'same_conversation_exact_request_template_changed_named_value',
                                        'old_value':ov,'new_value':nv,'constraint':slot,'conversation_sha256':h(row['conversation_hash'])})
                                break
                        if not change_cue:continue
                        # Constraint identity by the same lexical noun adjacent to
                        # a single numerical value, plus an explicit replacement cue.
                        matches=list(NUMBER.finditer(text))
                        if len(matches) not in (1,2):continue
                        nouns=set(re.findall(r'\b[a-z]{3,18}\b|[가-힣]{2,12}',text.casefold()))-{'actually','instead','change','please','make','that','could','would','should','want','need','rather','sorry'}
                        for old in reversed(us[max(0,at-5):at]):
                            oms=list(NUMBER.finditer(old['user']))
                            if len(oms)!=1:continue
                            ov=oms[0].group().strip()
                            if len(matches)==1:
                                nv=matches[0].group().strip()
                            else:
                                # Explicitly rejected old scalar followed by its
                                # replacement, or new scalar instead of old.
                                ovs=[m for m in matches if canonical(m.group())==canonical(ov)]
                                nvs=[m for m in matches if canonical(m.group())!=canonical(ov)]
                                if len(ovs)!=1 or len(nvs)!=1:continue
                                om,nm=ovs[0],nvs[0]
                                between=text[om.end():nm.start()] if om.start()<nm.start() else text[nm.end():om.start()]
                                if not (om.start()<nm.start() and re.search(r'말고|아니라|대신|\b(?:but|to)\b',between,re.I) or
                                        nm.start()<om.start() and re.search(r'\binstead of\b',between,re.I)):continue
                                nv=nm.group().strip()
                            common=nouns & set(re.findall(r'\b[a-z]{3,18}\b|[가-힣]{2,12}',old['user'].casefold()))
                            if canonical(ov)==canonical(nv) or (not common and new['language']=='English'):continue
                            constraint={'words','characters','sentences','paragraphs','minutes','seconds','hours','days','people','tickets','count','limit','length','budget','time','date','port','timeout','version','maximum','minimum','개','명','시','분','글자','문장'}
                            anchors=common & constraint
                            if new['language']!='English':
                                # Korean particles attach to nouns; require the
                                # same literal constraint stem in both turns.
                                anchors|={stem for stem in ('글자','문장','문단','시간','인원','포트','타임아웃','버전','예산','날짜','길이') if stem in text and stem in old['user']}
                                ounit=re.search(r'(시간|개월|글자|문장|문단|분|초|시|명|개|원|월|일|년|번|층|자|줄)$',ov)
                                nunit=re.search(r'(시간|개월|글자|문장|문단|분|초|시|명|개|원|월|일|년|번|층|자|줄)$',nv)
                                if ounit and nunit and ounit[1]==nunit[1]:anchors.add(ounit[1])
                            if not anchors:continue
                            self.pair(old,new,'newer_value',{'rule':'same_conversation_explicit_constraint_restatement_changed_number',
                                'old_value':ov,'new_value':nv,'constraint':sorted(anchors)[0],'conversation_sha256':h(row['conversation_hash'])})
                            break
                    self.stats['wildchat/conversations_examined']+=1
            self.stats['wildchat/shards_scanned']+=1
            done.add(path.name);self.progress_state['wildchat_shards']=sorted(done)
            self.checkpoint('wildchat',False)
            self.progress('wildchat')

    def progress(self,source):
        result={'stage':source,'new_pairs':len(self.newpairs),'counts':{'/'.join(k):v for k,v in self.cell_counts.items()},'statistics':dict(self.stats)}
        write(OUT/'relation-mining-progress.json',result)
        print(json.dumps({'stage':source,'new_pairs':len(self.newpairs),'statistics':dict(self.stats)}),flush=True)

    def finish(self):
        # A first-turn greeting has no earlier exchange in its own conversation.
        # Pair that genuine new exchange with one genuine independent existing
        # memory in the same split; throwaway depends on the whole new exchange,
        # not on pretending the two source conversations occurred in sequence.
        memories=defaultdict(list)
        for u in self.units.values():
            if courtesy(u):continue
            if u['source'].startswith('aihub') and not u.get('source_fact_summary_sha256'):continue
            memories[(u['source'],u['split'])].append(u)
        for new in list(self.units.values()):
            if not new.get('pending_first_courtesy'):continue
            pool=memories.get((new['source'],new['split']),[])
            if not pool:continue
            start=int(h('courtesy-existing:'+new['id'])[:8],16)%len(pool)
            for offset in range(min(len(pool),100)):
                old=pool[(start+offset)%len(pool)]
                if old['group_sha256']!=new['group_sha256'] and old['history']!=new['history']:
                    self.pair(old,new,'throwaway',{'rule':'whole_exchange_closed_courtesy_independent_existing_memory',
                        'old_group_sha256':old['group_sha256'],'new_group_sha256':new['group_sha256']})
                    break
        # Existing labels retain their audit decisions; migrate only whole groups.
        allpairs={p['pair_id']:p.copy() for p in self.original_pairs}
        allpairs.update(self.newpairs)
        ps=[]
        for p in allpairs.values():
            old,new=self.units[p['existing']],self.units[p['new']]
            if old['split']!=new['split']:continue
            if p['label']!='throwaway' and courtesy(new):continue
            p['split']=new['split'];ps.append(p)
        qs=[]
        for q in self.original_q:
            splits={self.units[c['unit_id']]['split'] for c in q['candidates']}
            if len(splits)==1:qs.append(q|{'split':next(iter(splits))})
        # Produce unrelated selection support within each source/language using
        # independent source groups. Reuse existing audit only for unchanged pairs.
        pools=defaultdict(list)
        for u in self.units.values():
            if u['split']=='selection_dev' and not courtesy(u):pools[(u['source'],u['language'])].append(u)
        for (source,lang),us in pools.items():
            if source=='oasst2':continue
            n=0
            for i,new in enumerate(us):
                if n>=90:break
                if source.startswith('aihub') and not new.get('source_fact_summary_sha256'):continue
                for old in us[i+1:i+100]:
                    if old['group_sha256']!=new['group_sha256'] and old['history']!=new['history']:
                        before=len(self.newpairs)
                        self.pair(old,new,'unrelated',{'rule':'distinct_source_group_selection_only','old_group_sha256':old['group_sha256'],'new_group_sha256':new['group_sha256']})
                        n+=len(self.newpairs)>before;break
        allpairs={p['pair_id']:p for p in ps};allpairs.update(self.newpairs)
        ps=list(allpairs.values())
        # Drop unused new units, preserving original unit inventory for provenance.
        used={p[k] for p in ps for k in ('existing','new')}|{c['unit_id'] for q in qs for c in q['candidates']}
        base_ids={u['id'] for u in rows(PRIVATE/'recovery-before-relation-mining/units.jsonl')}
        us=[u for u in self.units.values() if u['id'] in used or u['id'] in base_ids]
        # A migration can expose repeated courtesy text across splits. Quarantine
        # all affected pairs and units rather than leak identical exchanges.
        sigsplit=defaultdict(set)
        for u in us:sigsplit[u['exchange_sha256']].add(u['split'])
        conflict={s for s,v in sigsplit.items() if len(v)>1}
        bad={u['id'] for u in us if u['exchange_sha256'] in conflict}
        ps=[p for p in ps if p['new'] not in bad and p['existing'] not in bad]
        qs=[q for q in qs if all(c['unit_id'] not in bad for c in q['candidates'])]
        us=[u for u in us if u['id'] not in bad]
        self.stats['migration_exact_duplicate_units_quarantined']=len(bad)
        jsonl(PRIVATE/'units.jsonl',us);jsonl(PRIVATE/'save-candidates.jsonl',ps);jsonl(PRIVATE/'recall-candidates.jsonl',qs)
        write(OUT/'relation-mining.json',{'complete':True,'seed':SEED,'rules_version':'structural-recovery-v1',
            'statistics':dict(self.stats),'new_pair_ids':sorted(self.newpairs),
            'new_relation_counts':dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in ps if p['pair_id'] in self.newpairs)),
            'selection_policy':'whole source groups assigned by fixed hash; prior heldouts never selected',
            'coding_agent_generated':True,'aihub_external_text':False,'raw_text_in_git':False,'script_sha256':digest(Path(__file__))})
        m=read(OUT/'structural-candidates.json')
        m.update(unit_counts=dict(Counter('/'.join(u[k] for k in ('source','split','language')) for u in us)),
            save_counts=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in ps)),
            recall_counts=dict(Counter('/'.join(q[k] for k in ('source','split','language')) for q in qs)),
            relation_mining_sha256=digest(OUT/'relation-mining.json'))
        m['files']={n:digest(PRIVATE/(n+'.jsonl')) for n in ('units','save-candidates','recall-candidates')}
        write(OUT/'structural-candidates.json',m)
        print(json.dumps({'mining_complete':True,'units':len(us),'pairs':len(ps),'counts':m['save_counts']}),flush=True)


if __name__=='__main__':
    lower()
    ap=argparse.ArgumentParser();ap.add_argument('--sources',default='taskmaster,aihub,coding,wildchat')
    args=ap.parse_args();miner=Miner()
    for source in args.sources.split(','):
        if source not in miner.completed:
            getattr(miner,source)();miner.checkpoint(source)
    miner.finish()
