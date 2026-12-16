"""Verify the material int8 dev-score drop without changing the locked model."""
from collections import Counter
from pathlib import Path
import time
from librarian_round4b_data import HERE,OUT,LABELS,read
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import digest
from librarian_round4b_fit import checked_data,WEIGHTS
from librarian_round4b_report_v5 import selection_from_aggregates
import librarian_units_fit as fit


def main():
    lower();fit.require_gate()
    train=read(OUT/'train.json');assert train['complete']
    evaluation=read(OUT/'evaluation-round4b.json');assert evaluation['complete']
    qs,ps=checked_data()
    majority=Counter(p['label'] for p in ps if p['split']=='train').most_common(1)[0][0]
    qs=[q for q in qs if q['split']=='selection_dev'];ps=[p for p in ps if p['split']=='selection_dev']
    model=WEIGHTS/'onnx/model.onnx';began=time.monotonic()
    engine=fit.Runtime(model)
    qvalues=[engine.predict([(c['first'],c['second']) for c in q['candidates']],batch=4)[:,0].tolist() for q in qs]
    values=engine.predict([(p['first'],p['second']) for p in ps],batch=4)
    predictions=[LABELS[int(v[1:].argmax())] for v in values]
    metrics={'recall':fit.recall_metrics(qs,qvalues),'save':fit.save_metrics(ps,predictions,majority)}
    fp32=selection_from_aggregates(metrics)
    int8=selection_from_aggregates(evaluation['splits']['selection_dev'])
    write(OUT/'quantization-check.json',{'complete':True,'scope':'locked selection_dev only; no full FP32 benchmark',
        'manifest_sha256':digest(OUT/'manifest.json'),'train_log_sha256':digest(OUT/'train.json'),
        'evaluation_sha256':digest(OUT/'evaluation-round4b.json'),'script_sha256':digest(Path(__file__)),
        'runtime_script_sha256':digest(HERE/'librarian_units_fit.py'),
        'fp32_model_sha256':digest(model),'int8_model_sha256':evaluation['model_sha256'],
        'selected_checkpoint':train['selected_epoch'],'training_pytorch_score':train['best_dev_score'],
        'fp32_onnx':fp32,'int8_onnx':int8,'fp32_metrics':metrics,
        'fp32_score_delta_from_training':fp32['selection_score']-train['best_dev_score'],
        'int8_score_delta_from_fp32':int8['selection_score']-fp32['selection_score'],
        'seconds':time.monotonic()-began,'batch':4,
        'threads':engine.session.get_session_options().intra_op_num_threads,
        'used_to_reselect_or_retrain':False,'raw_text_included':False,'published':False})
    print({'complete':True,'fp32_score':fp32['selection_score'],'int8_score':int8['selection_score']},flush=True)


if __name__=='__main__':main()
