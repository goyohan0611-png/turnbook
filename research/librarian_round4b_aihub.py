"""Local-only AI Hub metadata recovery: keyword lists contain serialized phrases.

The first structural pass found zero literal keyword matches. This local pass
tokenizes the annotation field rather than treating each serialized list entry
as one indivisible keyword. Source utterances are never printed or uploaded.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
from librarian_round4b_data import Builder,DEST,OUT,PRIVATE,h,read,rows,jsonl
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest

STOP={'대화','이야기','관련','주제','대해서','대한','관한','그리고','그래서','하지만','있는','하는','하다','합니다','있다','이다','내용','세션','session','keyword','keywords'}


def keywords(values):
    # Some annotation entries are serialized comma/space/hashtag lists. Extract
    # literal metadata words; no stemming, model expansion, or semantic guesses.
    return sorted({w for value in values if isinstance(value,str)
                   for w in re.findall(r'[가-힣A-Za-z][가-힣A-Za-z0-9_-]{1,29}',value)
                   if w not in STOP},key=lambda w:(-len(w),w))


def main():
    lower()
    result_path=OUT/'aihub-label-recovery.json'
    if result_path.exists():
        assert read(result_path)['complete']
        return
    us=rows(PRIVATE/'units.jsonl')
    byhistory=defaultdict(list)
    for u in us:
        if u['source'].startswith('aihub'):
            byhistory[u['history']].append(u)
    b=Builder()
    found=set()
    stats=Counter()
    metadata=[]
    for n,path in enumerate(DEST.rglob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8-sig'))
        key=row.get('multisessionInfo',{}).get('multisessionID')
        if not key:
            continue
        source='aihub_tech' if 'tech' in path.parts else 'aihub_daily'
        hid=source+'-'+h(key)[:24]
        if hid not in byhistory or hid in found:
            continue
        found.add(hid)
        pool=byhistory[hid]
        ss=sorted(row.get('sessionInfo',[]),key=lambda s:int(re.sub(r'\D','',str(s.get('nthSession','0'))) or 0))
        metadata.append({'history':hid,'file':str(path),'sha256':digest(path)})
        for j,s in enumerate(ss):
            previous={str(t.get('sessionID')) for t in ss[:j]}
            if not s.get('prevSessionID') or str(s['prevSessionID']) not in previous:
                continue
            ks=keywords(s.get('sessionKeywords',[]))
            stats['keyword_fragments']+=len(ks)
            prev_text=json.dumps(s.get('prevAggregatedSummary',{}),ensure_ascii=False)
            for kw in ks:
                old=[u for u in pool if u['refs'][0][0]<j and kw in u['user']]
                new=[u for u in pool if u['refs'][0][0]==j and kw in u['user']]
                stats['fragments_with_previous_literal_match']+=bool(old)
                stats['fragments_with_current_literal_match']+=bool(new)
                later=[u for u in new if re.search(r'지난|저번|이어서|그때|전에|계속',u['user']) and
                       not re.search(r'아니라|말고|바꿨|변경했|만약|예를 들',u['user'])]
                # Within an explicitly linked episode, a literal keyword plus
                # an explicit reference to the prior session supports continuation.
                if len(kw)>=3 and old and later:
                    b.pair(old[-1],later[0],'same_task',{'rule':'linked_later_session_explicit_continuation_keyword',
                        'anchor':kw,'episode_sha256':h(key),'old_session':old[-1]['refs'][0][0],'new_session':j,
                        'metadata_file_sha256':metadata[-1]['sha256']})
                if kw in prev_text and len(old)==1:
                    target=old[0]
                    b.recall(target,'이전 세션에서 '+kw+'에 관해 무엇이라고 말했나요?',target['user'],kw,
                        {'rule':'previous_session_summary_and_explicit_user_fact','anchor':kw,
                         'episode_sha256':h(key),'question_session':j,'fact_session':target['refs'][0][0],
                         'metadata_file_sha256':metadata[-1]['sha256']},pool)
        if len(found)%100==0:
            print(json.dumps({'aihub_episodes_recovered':len(found),'selected_episodes':len(byhistory),
                              'save_pairs':len(b.saves),'recall':len(b.questions)}),flush=True)
        if len(found)==len(byhistory):
            break
    jsonl(PRIVATE/'aihub-metadata-index.jsonl',metadata)
    existing=rows(PRIVATE/'save-candidates.jsonl')
    before={(p['new'],p['existing']) for p in existing}
    for p in b.saves:
        if (p['new'],p['existing']) not in before:
            existing.append(p)
            before.add((p['new'],p['existing']))
    questions=rows(PRIVATE/'recall-candidates.jsonl')
    ids={q['qid'] for q in questions}
    for q in b.questions:
        if q['qid'] not in ids:
            questions.append(q)
            ids.add(q['qid'])
    jsonl(PRIVATE/'save-candidates.jsonl',existing)
    jsonl(PRIVATE/'recall-candidates.jsonl',questions)
    result={'complete':True,'script_sha256':digest(Path(__file__)),'reason':'serialized keyword field was not an atomic literal token',
        'selected_episodes':len(byhistory),'metadata_episodes_found':len(found),
        'save_pairs_added':len(b.saves),'recall_added':len(b.questions),'statistics':dict(stats),
        'rejections':dict(b.stats),'aihub_text_external':False}
    assert len(found)==len(byhistory),'SELECTED_AI_HUB_METADATA_MISSING'
    write(result_path,result)
    m=read(OUT/'structural-candidates.json')
    m['save_counts']=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in existing))
    m['recall_counts']=dict(Counter('/'.join(q[k] for k in ('source','split','language')) for q in questions))
    for name in ('save-candidates','recall-candidates'):
        m['files'][name]=digest(PRIVATE/(name+'.jsonl'))
    m['aihub_label_recovery_sha256']=digest(result_path)
    write(OUT/'structural-candidates.json',m)


if __name__=='__main__':
    main()
