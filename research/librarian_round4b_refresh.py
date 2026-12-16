"""Refresh code headers and derive recall labels from actual changed Python ASTs.

No guessed enclosing functions: incomplete fragments are skipped. Only complete
named declarations whose AST changed (or was added) become symbol metadata.
Old failed coding recall templates remain excluded.
"""
from __future__ import annotations
import ast
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import textwrap
from librarian_round4b_data import Builder,HERE,OUT,PRIVATE,read,rows,jsonl,prepare,h,safe_text
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_units import prepared_pair


def declarations(text):
    try:
        tree=ast.parse(textwrap.dedent(text))
    except (SyntaxError,ValueError,TypeError):
        return None
    result={}
    def visit(node,prefix=''):
        for child in ast.iter_child_nodes(node):
            if isinstance(child,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                name=prefix+child.name
                result[name]={'kind':'class' if isinstance(child,ast.ClassDef) else 'function',
                              'ast':ast.dump(child,include_attributes=False)}
                visit(child,name+'.')
            else:
                visit(child,prefix)
    visit(tree)
    return result


def main():
    lower()
    assert not (OUT.parent.parent.parent/'.turnbook-handoff/training-running').exists()
    us=rows(PRIVATE/'units.jsonl')
    ps=rows(PRIVATE/'save-candidates.jsonl')
    qs=rows(PRIVATE/'recall-candidates.jsonl')
    b=Builder()
    before=Counter()
    after=Counter()
    symbols=0
    for u in us:
        files=u['header'].get('files_changed',[])
        names=[str(p).replace('\\','/').rsplit('/',1)[-1] for p in files]
        if names:
            before['file_units']+=1
            before['save_missing_all_filenames']+=not any(n in u['prepared_save_text'] for n in names)
        edit=u.get('coding_evidence')
        if edit and edit['file'].endswith('.py'):
            old=declarations(edit['old_value'])
            new=declarations(edit['new_value'])
            if old is not None and new is not None:
                changed=[{'name':name,'kind':value['kind'],'new_ast_sha256':h(value['ast'])}
                         for name,value in new.items() if safe_text(name) and
                         (name not in old or value['ast']!=old[name]['ast'])]
                if changed:
                    u['header']['symbols_changed']=changed
                    u['header_text']+='\nSymbols: '+', '.join(item['name'] for item in changed)
                    u['text']=u['header_text']+'\nUser: '+u['user']+'\nAssistant: '+u['assistant']
                    u['original_builder_source_sha256']=u['source_sha256']
                    base={k:u[k] for k in ('id','history','refs','header','header_text','user','assistant','version','text')}
                    base.update(previous_id=None,next_id=None)
                    u['source_sha256']=hashlib.sha256(json.dumps(base,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                    symbols+=1
        u['prepared_text']=prepare(u,b.tok,96)
        u['prepared_save_text']=prepare(u,b.tok,62)
        if names:
            after['file_units']+=1
            after['save_missing_all_filenames']+=not any(n in u['prepared_save_text'] for n in names)
    units={u['id']:u for u in us}
    changed_ids=set()
    kept=[]
    train_loss=Counter()
    for p in ps:
        a,z=prepared_pair(units[p['new']]['prepared_save_text'],units[p['existing']]['prepared_save_text'],b.tok)
        if (a,z)!=(p['first'],p['second']):
            changed_ids.add(p['pair_id'])
        p=p|{'first':a,'second':z}
        e=p['evidence']
        sufficient=p.get('input_sufficient',True)
        if p['label']=='newer_value' and e.get('old_value') and e.get('new_value'):
            sufficient=e['old_value'].casefold() in z.casefold() and e['new_value'].casefold() in a.casefold()
        if p['label']=='same_task' and e.get('anchor'):
            sufficient=e['anchor'].casefold() in a.casefold() and e['anchor'].casefold() in z.casefold()
        p['input_sufficient']=sufficient
        if not sufficient and p['split']=='train':
            train_loss[p['source']+'/'+p['label']]+=1
            continue
        kept.append(p)
    for q in qs:
        old=[(c['first'],c['second']) for c in q['candidates']]
        for c in q['candidates']:
            c['first'],c['second']=prepared_pair(q['query'],units[c['unit_id']]['prepared_text'],b.tok)
        if old!=[(c['first'],c['second']) for c in q['candidates']]:
            changed_ids.add(q['qid'])
    byhistory=defaultdict(list)
    for u in us:
        if u['source']=='coding':
            byhistory[u['history']].append(u)
    # New strict templates: a unique, explicitly changed declaration and a
    # visible function/class name. Each positive is independently auditable.
    for pool in byhistory.values():
        if len(pool)<10:
            continue
        counts=Counter(item['name'] for u in pool for item in u['header'].get('symbols_changed',[]))
        for u in pool:
            for item in u['header'].get('symbols_changed',[]):
                name=item['name']
                if counts[name]!=1 or name not in u['prepared_text']:
                    continue
                file=u['coding_evidence']['file']
                b.recall(u,'Which file was edited when updating the '+item['kind']+' '+name+'?',file,name,
                         {'rule':'unique_changed_declaration_ast_diff','symbol':name,'kind':item['kind'],
                          'file':file,'new_ast_sha256':item['new_ast_sha256'],
                          'tool_result_sha256':u['coding_evidence']['result_sha256']},pool)
                break
    qs.extend(b.questions)
    retired=PRIVATE/'before-file-and-symbol-refresh'
    retired.mkdir(exist_ok=True)
    for name in ('audit.json','manifest.json','protocol.json','data-integrity.json'):
        path=OUT/name
        if path.exists():
            assert path.resolve().is_relative_to(OUT.resolve())
            shutil.move(str(path),str(retired/name))
    answers=rows(PRIVATE/'audit-answers.jsonl')
    jsonl(retired/'audit-answers-before.jsonl',answers)
    jsonl(PRIVATE/'audit-answers.jsonl',[r for r in answers if r['id'] not in changed_ids])
    for name,rs in [('units',us),('save-candidates',kept),('recall-candidates',qs)]:
        jsonl(PRIVATE/(name+'.jsonl'),rs)
    report={'complete':True,'before':dict(before),'after':dict(after),'units_with_changed_ast_symbols':symbols,
        'strict_changed_declaration_recall_added':len(b.questions),'affected_audits_invalidated':len(changed_ids),
        'new_train_input_loss_exclusions':dict(train_loss),'preparation':'basename-first prefix header, actual AST-changed symbols, question-independent body head/tail',
        'script_sha256':digest(Path(__file__)),'no_guessed_function_scopes':True}
    write(OUT/'file-symbol-preparation.json',report)
    m=read(OUT/'structural-candidates.json')
    m['pre_header_refresh_collection_script_sha256']=m['script_sha256']
    m['script_sha256']=digest(HERE/'librarian_round4b_data.py')
    m['preparation']='round4b-basename-symbols-head-tail-v3'
    m['save_counts']=dict(Counter('/'.join(p[k] for k in ('source','split','language','label')) for p in kept))
    m['recall_counts']=dict(Counter('/'.join(q[k] for k in ('source','split','language')) for q in qs))
    for name in ('units','save-candidates','recall-candidates'):
        m['files'][name]=digest(PRIVATE/(name+'.jsonl'))
    m['file_symbol_preparation_sha256']=digest(OUT/'file-symbol-preparation.json')
    write(OUT/'structural-candidates.json',m)
    print(report,flush=True)


if __name__=='__main__':
    main()
