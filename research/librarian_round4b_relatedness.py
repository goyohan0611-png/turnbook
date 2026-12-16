"""Post-selection polarity diagnostic; aggregate output only, all text stays local."""
from pathlib import Path
from librarian_round4b_data import HERE,OUT,PRIOR,LANGS,read,rows
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_fit import checked_data,WEIGHTS
from librarian_round4b_eval import recall_relatedness
import librarian_units_fit as fit

SPLITS=('test','unseen','old_heldout','probe','wildchat_heldout','aihub_heldout','taskmaster_heldout','coding_heldout')


def polarity_metrics(records,scores):
    higher=recall_relatedness(records,scores)
    lower=recall_relatedness(records,[-float(score) for score in scores])
    value={'n':higher['n'],'same_task_n':higher['same_task_n'],'unrelated_n':higher['unrelated_n'],
        'raw_auc':higher['auc'],'reversed_auc':lower['auc'],
        'higher_threshold_accuracy':higher['best_threshold_accuracy'],
        'lower_threshold_accuracy':lower['best_threshold_accuracy'],
        'higher_threshold':higher['best_threshold'],
        'lower_threshold':-lower['best_threshold'] if lower['best_threshold'] is not None else None,
        'majority_baseline':higher['majority_baseline'],
        'direction_free_auc':None,'best_direction_accuracy':None,'best_direction':None,
        'polarity_and_threshold_fitted_on_evaluation_split':True,'used_for_training_or_selection':False}
    if higher['auc'] is not None:
        value['direction_free_auc']=max(higher['auc'],lower['auc'])
        direction='higher' if higher['best_threshold_accuracy']>=lower['best_threshold_accuracy'] else 'lower'
        value.update(best_direction=direction,best_direction_accuracy=value[direction+'_threshold_accuracy'])
    return value


def main():
    lower();fit.require_gate()
    assert read(OUT/'train.json')['complete'] and read(OUT/'evaluation-round4b.json')['complete']
    _,real=checked_data();old=rows(PRIOR/'save.jsonl')
    sources={spec['id']:(spec.get('source','').replace('\\','/').rsplit('/',1)[0]
        if spec.get('source') else 'round3_generated') for spec in read(PRIOR/'protocol.json')['histories']}
    for record in old:record.setdefault('source',sources.get(record['id'],'historical_source_unrecorded'))
    model=WEIGHTS/'onnx/model.int8.onnx'
    identity={'model_sha256':digest(model),'manifest_sha256':digest(OUT/'manifest.json'),
        'evaluation_sha256':digest(OUT/'evaluation-round4b.json'),
        'runtime_script_sha256':digest(HERE/'librarian_units_fit.py'),
        'historical_manifest_sha256':digest(PRIOR/'manifest.json'),
        'historical_protocol_sha256':digest(PRIOR/'protocol.json'),'script_sha256':digest(Path(__file__))}
    path=OUT/'relatedness-polarity.json'
    result=read(path) if path.exists() else {'complete':False,'splits':{},'raw_text_included':False}|identity
    assert all(result.get(k)==v for k,v in identity.items()),'POLARITY_DIAGNOSTIC_IDENTITY_CHANGED'
    engine=fit.Runtime(model)
    result['inference']={'batch':4,'threads':engine.session.get_session_options().intra_op_num_threads,
        'all_relation_batch_context_preserved':True}
    for split in SPLITS:
        if split in result['splits']:continue
        ps=[p for p in (old if split in SPLITS[:4] else real) if p['split']==split]
        # Preserve the original all-relation batch4 context: dynamic int8 scales
        # can depend on the other rows in a batch. Filter labels after inference.
        scores=engine.predict([(p['first'],p['second']) for p in ps],batch=4)[:,0] if ps else []
        tags={'all':list(range(len(ps)))}
        tags.update({lang:[i for i,p in enumerate(ps) if p['language']==lang] for lang in LANGS})
        tags.update({'source:'+source+'/'+lang:[i for i,p in enumerate(ps)
                     if p['source']==source and p['language']==lang]
                     for source in sorted({p['source'] for p in ps}) for lang in LANGS})
        tags.update({'domain:'+domain+'/'+lang:[i for i,p in enumerate(ps)
                     if p.get('domain')==domain and p['language']==lang]
                     for domain in sorted({p.get('domain') for p in ps if p.get('domain')}) for lang in LANGS})
        values={tag:polarity_metrics([ps[i] for i in indexes],[scores[i] for i in indexes])
                for tag,indexes in tags.items()}
        original=read(OUT/'evaluation-round4b.json')['relatedness_from_recall'][split]
        for tag,value in values.items():
            expected=original[tag]['auc']
            assert (value['raw_auc'] is None)==(expected is None)
            if expected is not None:assert abs(value['raw_auc']-expected)<1e-10,'INT8_BATCH_CONTEXT_OR_SCORES_CHANGED'
        result['splits'][split]=values;write(path,result)
        print({'split':split,'save_pairs':len(ps),'complete':True},flush=True)
    result['complete']=True;write(path,result)


if __name__=='__main__':main()
