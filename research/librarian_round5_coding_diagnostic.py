"""Reproduce OLD int8 coding predictions; semantic adjudication, never training."""
from collections import Counter

from librarian_round5_data import (OLD,OUT,PRIVATE,h,read,rows,write,jsonl,digest,lower,consensus)


def main():
    lower()
    from librarian_units_fit import Runtime
    labels=('newer_value','same_task','throwaway','unrelated')
    model=OLD/'weights/onnx/model.int8.onnx'
    ps=[p for p in rows(OLD/'private/save.jsonl') if p['split']=='coding_heldout']
    engine=Runtime(model,threads=4)
    values=engine.predict([(p['first'],p['second']) for p in ps],batch=4)
    predicted=[labels[int(v[1:].argmax())] for v in values]
    confusion={a:dict(Counter(pred for p,pred in zip(ps,predicted) if p['label']==a)) for a in labels}
    expected=read(OLD/'evaluation-round4b.json')['splits']['coding_heldout']['save']['all']['confusion']
    assert all(confusion[a].get(b,0)==expected[a][b] for a in labels for b in labels),'OLD_INT8_CONTEXT_REPRODUCTION_FAILED'
    plans=list(rows(PRIVATE/'gold-label-plan.jsonl'))
    semantic,_=consensus(plans);judged={p['id']:p for p in semantic}
    cells=Counter();details=[]
    for p,pred in zip(ps,predicted):
        if p['label']!='unrelated':continue
        pid=h(p['existing']+'\0'+p['new']);q=judged.get(pid)
        if q:
            related=q['labels']['related']
            cell='old_structural_label_wrong' if related else 'old_same_task_prediction_wrong'
            if pred=='same_task':cells[cell]+=1
            if pred=='same_task' and p.get('input_sufficient') is False:cells[cell+'_old_input_insufficient']+=1
            cells['all_unrelated_semantic_related' if related else 'all_unrelated_semantic_unrelated']+=1
        else:cells['not_adjudicated_or_disagreed']+=1
        details.append({'id':pid,'original_label':p['label'],'old_prediction':pred,
                       'consensus':q['labels'] if q else None,'gold_half':q.get('gold_half') if q else None})
    jsonl(PRIVATE/'coding-heldout-adjudication.jsonl',details)
    write(OUT/'coding-diagnostic.json',{'old_confusion_reproduced':True,'old_unrelated_n':455,
          'old_unrelated_predicted_same_task_n':259,'semantic_adjudication':dict(cells),
          'model_sha256':digest(model),'predictions_sha256':digest(PRIVATE/'coding-heldout-adjudication.jsonl'),
          'training_or_selection_use':False,'raw_text_included':False,
          'limitation':'Counts not adjudicated include lineage exclusion, semantic disagreement and uncertainty; no extrapolation.'})


if __name__=='__main__':main()
