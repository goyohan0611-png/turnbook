"""Training-only preflight audit found slot spelling/options, not replacements.

Reject the old permissive rule before final independent source/relation audits.
No model score or heldout error is used, and no Codex-proposed replacement label
is incorporated. Only literal source structure is filtered more conservatively.
"""
from __future__ import annotations
from collections import Counter
import re
from pathlib import Path
from librarian_round4b_data import OUT,PRIVATE,read,rows,jsonl,h
from librarian_round4b_sources import digest
from librarian_round4b_extract import lower,write

TERMS=re.compile(r'(?<![A-Za-z0-9])(?:AI|API|DNA|RNA|mRNA|PCR|CRISPR|CPU|GPU|NPU|RAM|ROM|SSD|HDD|IoT|ICT|'
                 r'LED|OLED|LCD|VR|AR|MR|XR|GPS|GIS|LTE|5G|6G|TCP|IP|HTTP|HTTPS|URL|USB|'
                 r'CAD|CAM|CNC|MRI|CT|PET|ECG|EEG|fMRI|NASA|NLP|CNN|RNN|LSTM|GAN|LLM|BERT|GPT|'
                 r'Python|Rust|React|TypeScript|JavaScript|SQL|Docker|Git|GitHub|CSS|HTML|JSON|Node|'
                 r'npm|pip|async|server|database|algorithm|blockchain|quantum|bitcoin|WiFi|Bluetooth)(?![A-Za-z0-9])',re.I)


def canonical(value):
    text=value.casefold()
    numbers=dict(zip(('one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'),map(str,range(1,13))))
    for word,number in numbers.items():
        text=re.sub(r'\b'+word+r'\b',number,text)
    text=re.sub(r'[^a-z0-9]','',text)
    text=re.sub(r'(?<=\d)00(?=(?:am|pm)$)','',text)
    return text[:-1] if len(text)>4 and text.endswith('s') else text


def committed_change(pair,units):
    old,new=units[pair['existing']],units[pair['new']]
    e=pair['evidence']
    ov,nv=e['old_value'],e['new_value']
    if canonical(ov)==canonical(nv):
        return False
    for value,text in ((ov,old['user']),(nv,new['user'])):
        if not re.search(r'(?<!\w)'+re.escape(value)+r'(?!\w)',text,re.I):
            return False  # truncated/misaligned annotation boundaries
    # A request about an option or a conditional is not a changed commitment.
    if '?' in new['user'] or '?' in old['user']:
        return False
    if re.search(r'\b(?:if|maybe|perhaps|what about|how much|how about|could|might|possibly)\b',new['user'],re.I):
        return False
    if re.search(r'\b(?:if|maybe|what about|how much|how about)\b',old['user'],re.I):
        return False
    if e['slot'].endswith(('type.seating','type.ride')):
        return bool(re.search(r'\b(?:switch|change|make that|want|prefer|book|order|take|choose|go with)\b',new['user'],re.I))
    return True


def main():
    lower()
    path=OUT/'rule-refinement.json'
    if path.exists():
        assert read(path)['final_candidate_sha256']==digest(PRIVATE/'save-candidates.jsonl')
        return
    unit_rows=rows(PRIVATE/'units.jsonl')
    language_changes=Counter()
    for u in unit_rows:
        if u['source'].startswith('aihub'):
            # Short native Korean replies (e.g. acknowledgements) must not be
            # misreported as English because they contain <10 Hangul letters.
            lang='Korean with English technical terms' if TERMS.search(u['user']) else 'Korean'
            if lang!=u['language']:
                language_changes[u['language']+' -> '+lang]+=1
            u['language']=lang
    units={u['id']:u for u in unit_rows}
    seq=rows(PRIVATE/'save-candidates.jsonl')
    original=digest(PRIVATE/'save-candidates.jsonl')
    out=[]
    rejects=Counter()
    for p in seq:
        if p['source'].startswith('aihub'):
            p=p|{'language':units[p['new']]['language']}
        if p['source']=='taskmaster' and p['label']=='newer_value' and not committed_change(p,units):
            rejects[p['split']]+=1
        else:
            out.append(p)
    jsonl(PRIVATE/'save-candidates.jsonl',out)
    jsonl(PRIVATE/'units.jsonl',unit_rows)
    questions=rows(PRIVATE/'recall-candidates.jsonl')
    for q in questions:
        if q['source'].startswith('aihub'):
            target=next(c['unit_id'] for c in q['candidates'] if c['label'])
            q['language']=units[target]['language']
    jsonl(PRIVATE/'recall-candidates.jsonl',questions)
    evidence={'complete':True,'reason':'training-only blind preflight: 8/12 replacements, 4/12 same-task alternatives or spelling variants',
        'preflight_audit_n':12,'preflight_agreement':8/12,'preflight_training_only':True,
        'old_rule_rejected':True,'new_rule_requires':'word-aligned distinct canonical values, no questions/conditionals, explicit selection for seating/ride',
        'no_corrected_model_labels_used':True,'independent_final_audit_required':True,
        'rejected_by_split':dict(rejects),'original_candidate_sha256':original,
        'aihub_language_metadata_changes':dict(language_changes),'technical_terms_pattern':TERMS.pattern,
        'final_candidate_sha256':digest(PRIVATE/'save-candidates.jsonl'),'script_sha256':digest(Path(__file__))}
    write(path,evidence)
    m=read(OUT/'structural-candidates.json')
    m['save_counts']=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in out))
    m['unit_counts']=dict(Counter('/'.join(u[k] for k in ('source','split','language')) for u in unit_rows))
    m['recall_counts']=dict(Counter('/'.join(q[k] for k in ('source','split','language')) for q in questions))
    m['files']['save-candidates']=digest(PRIVATE/'save-candidates.jsonl')
    m['files']['units']=digest(PRIVATE/'units.jsonl')
    m['files']['recall-candidates']=digest(PRIVATE/'recall-candidates.jsonl')
    m['refinement_sha256']=digest(path)
    write(OUT/'structural-candidates.json',m)
    print({'refinement_rejected':dict(rejects)})


if __name__=='__main__':
    main()
