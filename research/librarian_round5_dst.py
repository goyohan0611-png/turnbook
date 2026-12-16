"""Pinned public DST sources; license verification precedes dialogue download.

Human state transitions generate candidates, never fabricated sentences. Every
gold item and every admitted training item still gets both semantic passes.
"""
from collections import Counter,defaultdict
import re
import requests

from librarian_round5_data import (PRIVATE,OUT,h,read,rows,write,jsonl,digest,lower,make_pair,Components)

SPECS={
 'multiwoz':('budzianowski/multiwoz','LICENSE','MIT','The MIT License'),
 'sgd':('google-research-datasets/dstc8-schema-guided-dialogue','LICENSE.txt','CC-BY-SA-4.0','Attribution-ShareAlike 4.0'),
 'wos':('KLUE-benchmark/KLUE','License.md','CC-BY-SA-4.0','Attribution-ShareAlike 4.0')}


def get(url):
    r=requests.get(url,timeout=(30,180));r.raise_for_status();return r


def acquire():
    manifests=[]
    for src,(repo,license_path,license_name,marker) in SPECS.items():
        inv=read(PRIVATE/(src+'-inventory.json'))
        if 'commit_sha' not in inv:
            branch='main' if src=='wos' else 'master'
            inv['commit_sha']=get(f'https://api.github.com/repos/{repo}/commits/{branch}').json()['sha']
            # Retain the tree ID separately: raw URLs require a commit revision.
            commit=get(f'https://api.github.com/repos/{repo}/commits/'+inv['commit_sha']).json()
            assert inv['sha'] in (commit['sha'],commit['commit']['tree']['sha']),'SOURCE_TREE_CHANGED_REFRESH_INVENTORY'
            write(PRIVATE/(src+'-inventory.json'),inv)
        rev=inv['commit_sha']
        base=f'https://raw.githubusercontent.com/{repo}/{rev}/'
        folder=PRIVATE/'dst'/src;folder.mkdir(parents=True,exist_ok=True)
        lic=get(base+license_path).text
        assert marker in lic,'UNCONFIRMED_LICENSE_SKIP_'+src
        (folder/'LICENSE.txt').write_text(lic,encoding='utf8')
        record={'source':src,'repository':repo,'revision':rev,'license':license_name,
                'license_url':base+license_path,'license_sha256':h(lic),'research_use_allowed':True,
                'license_checked_before_data_download':True,'files':[]}
        write(OUT/(src+'-source.json'),record)
        paths=[v['path'] for v in inv['tree'] if
               ('data/MultiWOZ_2.2/train/dialogues_' in v['path'] if src=='multiwoz' else
                v['path'].startswith('train/dialogues_') if src=='sgd' else
                v['path']=='klue_benchmark/wos-v1.1/wos-v1.1_train.json')]
        # 17 MultiWOZ shards / all WoS / first 24 SGD shards are ample for a
        # 200+ item independent audit with whole-dialogue reservation.
        paths=sorted(paths)[:24 if src=='sgd' else 100]
        for path in paths:
            target=folder/path.rsplit('/',1)[-1]
            if not target.exists():target.write_bytes(get(base+path).content)
            record['files'].append({'path':str(target.relative_to(OUT)).replace('\\','/'),'url':base+path,
                                    'sha256':digest(target),'bytes':target.stat().st_size})
        write(OUT/(src+'-source.json'),record);manifests.append(record)
        print({'dst_downloaded':src,'files':len(paths)},flush=True)
    return manifests


def state_of(turn,src):
    if src=='wos':
        state={}
        for item in turn.get('state',[]):
            parts=item.split('-',2)
            if len(parts)==3:state['-'.join(parts[:2])]=(parts[2].strip().casefold(),)
        return state
    state={}
    for frame in turn.get('frames',[]):
        for slot,values in frame.get('state',{}).get('slot_values',{}).items():
            # MultiWOZ slot names already carry the domain prefix.
            key=slot if src=='multiwoz' else frame['service']+'::'+slot
            state[key]=tuple(sorted(str(v).strip().casefold() for v in values))
    return state


def build():
    from librarian_round4_data import safe_text
    acquire();pairs={};stats=Counter()
    for src in SPECS:
        files=read(OUT/(src+'-source.json'))['files']
        for file in files:
            data=read(OUT/file['path'])
            for row in data:
                key=row.get('dialogue_id') or row.get('guid')
                turns=row.get('turns',row.get('dialogue',[]))
                if not key:continue
                stats[src+'/dialogues']+=1;last={};previous=None
                for at in range(len(turns)-1):
                    t,n=turns[at:at+2]
                    role=t.get('speaker',t.get('role','')).lower()
                    nextrole=n.get('speaker',n.get('role','')).lower()
                    if role!='user' or nextrole not in ('system','assistant','sys'):continue
                    a=t.get('utterance',t.get('text',''));b=n.get('utterance',n.get('text',''))
                    if not a.strip() or not b.strip() or len(a)+len(b)>9000 or not safe_text(a+'\n'+b):continue
                    state=state_of(t,src)
                    u={'id':src+'-'+h(key+':'+str(at)),'source':src,'user':a,'assistant':b,'history':src+'-'+h(key),
                       'refs':[[0,at],[0,at+1]],'exchange_sha256':h(a+'\0'+b),'group_sha256':h(src+':'+key),
                       'language':'Korean' if src=='wos' else 'English','header':{},'dst_state':state}
                    changed=[(slot,last[slot]) for slot,v in state.items() if slot in last and last[slot][1]!=v]
                    # Value changes remain candidates even without a cue word;
                    # two semantic passes can reject implicit or mistaken states.
                    if changed:
                        slot,(old,values)=changed[0]
                        p=make_pair(old,u,'dst_changed_slot')
                        if p:
                            p['slot_labels']={'related':True,'throwaway':False,'supersedes':True}
                            p['slot_evidence']={'slot':slot,'old_values':values,'new_values':state[slot]}
                            pairs.setdefault(p['id'],p)
                    elif previous and state:
                        shared=set(previous['dst_state'])&set(state)
                        if shared:
                            kind='dst_restatement_or_confirmation' if state==previous['dst_state'] else 'dst_new_slot_added'
                            p=make_pair(previous,u,kind)
                            if p:
                                p['slot_labels']={'related':True,'throwaway':False,'supersedes':False}
                                p['slot_evidence']={'shared_slots':sorted(shared),'new_slots':sorted(set(state)-set(previous['dst_state']))}
                                pairs.setdefault(p['id'],p)
                    for slot,v in state.items():
                        if slot not in last or last[slot][1]!=v:last[slot]=(u,v)
                    previous=u
    graph=Components();owners=defaultdict(set)
    historical=set(read(PRIVATE/'lineage-base.json')['historical_sigs'])
    for p in pairs.values():
        graph.union(*p['keys'])
        for u in (p['existing'],p['new']):
            sig=u['exchange_sha256']
            owners[sig].add(p['new']['history'])
    for p in pairs.values():
        p['component_ids']=[graph.find(p['keys'][0])]
        # Whole dialogue determines reservation before labels. Generic duplicate
        # exchanges are quarantined, rather than connecting every booking through
        # the same closing greeting and collapsing all dialogues into one fold.
        p['dst_partition']='gold' if int(h('dst-gold:'+p['component_ids'][0])[:8],16)%4==0 else 'training'
    sig_folds=defaultdict(set)
    for p in pairs.values():
        for u in (p['existing'],p['new']):sig_folds[u['exchange_sha256']].add(p['dst_partition'])
    blocked_sigs=historical|{sig for sig,folds in sig_folds.items() if len(folds)>1 or len(owners[sig])>3}
    before=len(pairs)
    pairs={k:p for k,p in pairs.items() if all(u['exchange_sha256'] not in blocked_sigs for u in (p['existing'],p['new']))}
    stats['duplicate_exchange_pairs_quarantined']=before-len(pairs)
    jsonl(PRIVATE/'dst-candidates.jsonl',pairs.values())
    write(OUT/'dst-mining.json',{'counts':dict(stats),'candidate_counts':dict(Counter(p['source']+'/'+p['dst_partition']+'/'+p['mining_stratum'] for p in pairs.values())),
          'candidate_sha256':digest(PRIVATE/'dst-candidates.jsonl'),'raw_text_included':False})
    print({'dst_candidates':len(pairs),'cells':dict(Counter(p['source']+'/'+p['dst_partition']+'/'+str(p['slot_labels']['supersedes']) for p in pairs.values()))},flush=True)


if __name__=='__main__':lower();build()
