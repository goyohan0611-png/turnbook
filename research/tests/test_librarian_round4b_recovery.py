"""Synthetic-only regression for dev coverage and group leakage on recovery."""
import collections
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import librarian_round4b_mining_audit as audit
import librarian_round4b_fit as fit
from librarian_round4b_eval import historical_f1,recall_relatedness
from librarian_round4_fit import macro_f1
from librarian_round4b_report_v5 import selection_from_aggregates
from librarian_round4b_relatedness import polarity_metrics
from librarian_round4b_data import jsonl
from librarian_round4b_extract import write
from librarian_round4b_mine import courtesy,courtesy_text,numeric_template,artifacts


class SelectionRecoveryTests(unittest.TestCase):
    def test_reverse_polarity_is_reported_as_a_posthoc_upper_bound(self):
        records=[{'label':label} for label in ('same_task','same_task','unrelated','unrelated')]
        value=polarity_metrics(records,[1.,1.,2.,2.])
        self.assertEqual(value['raw_auc'],0.)
        self.assertEqual(value['reversed_auc'],1.)
        self.assertEqual(value['best_direction'],'lower')
        self.assertEqual(value['best_direction_accuracy'],1.)
        self.assertEqual(value['lower_threshold'],1.)
        self.assertTrue(value['polarity_and_threshold_fitted_on_evaluation_split'])
        self.assertFalse(value['used_for_training_or_selection'])

    def test_int8_revalidation_pools_korean_confusion_before_fixed_four_f1(self):
        def cell(labels):
            matrix={a:{b:int(a==b and a in labels) for b in fit.LABELS} for a in fit.LABELS}
            return {'n':len(labels),'confusion':matrix}
        split={'save':{fit.LANGS[0]:cell(fit.LABELS),fit.LANGS[1]:cell(['same_task']),
                       fit.LANGS[2]:cell(['unrelated'])},
               'recall':{lang:{'n':1,'@1':1.} for lang in fit.LANGS}}
        result=selection_from_aggregates(split)
        self.assertAlmostEqual(result['selection_score'],.875)
        self.assertEqual(result['groups']['Korean']['save_n'],2)
        self.assertFalse(result['used_to_reselect_model'])

    def test_recall_relatedness_auc_ties_and_oracle_threshold(self):
        records=[{'label':label} for label in ('unrelated','same_task','unrelated','same_task','newer_value')]
        value=recall_relatedness(records,[0.,1.,1.,2.,100.])
        self.assertEqual(value['n'],4)
        self.assertAlmostEqual(value['auc'],.875)
        self.assertEqual(value['best_threshold_accuracy'],.75)
        self.assertEqual(value['best_threshold'],2.)
        tied=recall_relatedness(records,[1.,1.,1.,1.,100.])
        self.assertEqual(tied['auc'],.5)
        self.assertEqual(tied['best_threshold_accuracy'],.5)
        self.assertIsNone(recall_relatedness([{'label':'same_task'}],[1.])['auc'])
        self.assertIsNone(recall_relatedness([],[])['best_threshold_accuracy'])

    def test_frozen_confusion_f1_preserves_supported_class_semantics(self):
        gold=['newer_value','newer_value','throwaway','throwaway','throwaway']
        predicted=['newer_value','same_task','throwaway','throwaway','newer_value']
        matrix={label:{other:0 for other in fit.LABELS} for label in fit.LABELS}
        for actual,guess in zip(gold,predicted):matrix[actual][guess]+=1
        value={'confusion':matrix}
        historical_f1(value)
        score,relations=macro_f1([{'label':label} for label in gold],predicted)
        self.assertAlmostEqual(value['macro_f1'],score)
        self.assertEqual(value['f1_per_relation'],relations)

    def test_partial_mining_cannot_create_a_stale_audit_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);private=root/'private';private.mkdir()
            previous=audit.OUT,audit.PRIVATE
            audit.OUT,audit.PRIVATE=root,private
            try:
                write(root/'relation-mining.json',{'complete':False})
                with self.assertRaises(AssertionError):audit.audit(SimpleNamespace(plan_only=True))
                self.assertFalse((private/'before-selection-topup').exists())
            finally:audit.OUT,audit.PRIVATE=previous

    def test_whole_courtesy_keeps_content_and_exact_request_identity(self):
        self.assertTrue(audit.unambiguous_taskmaster_courtesy('Okay, thank you!'))
        self.assertTrue(audit.unambiguous_taskmaster_courtesy('Bye, have a good day!'))
        for decision in ('Yes please.', 'No, thanks.', 'Okay.', 'Sure, thank you.'):
            self.assertFalse(audit.unambiguous_taskmaster_courtesy(decision))
        self.assertTrue(courtesy({'user':'안녕하세요! 😊','assistant':'안녕하세요! 무엇을 도와드릴까요?'}))
        self.assertTrue(courtesy({'user':'고마워요!','assistant':'천만에요! 좋은 하루 보내세요. 😊'}))
        self.assertFalse(courtesy({'user':'고마워요!','assistant':'포트를 8080으로 변경했습니다.'}))
        self.assertFalse(courtesy({'user':'Please set the port to 8080.','assistant':'Okay!'}))
        self.assertEqual(numeric_template('Write a 100-word essay about apiaries.'),numeric_template('Write a 200-word essay about apiaries.'))
        self.assertNotEqual(numeric_template('Write 100 words about cats.'),numeric_template('Write 200 words about dogs.'))
        self.assertIn('calculate_area',artifacts({'user':'Explain this code.','assistant':'def calculate_area(width):\n    return width * width'}))
        self.assertNotIn('returns',artifacts({'user':'Explain this code.','assistant':'This function returns the computed result.'}))
        self.assertTrue(audit.committed_request('Write a 200-word essay about apiaries.'))
        self.assertTrue(audit.committed_request('Give me a 200-word essay about apiaries.'))
        self.assertFalse(audit.committed_request('Give me the price of a 3-day pass.'))
        self.assertTrue(audit.committed_request('200자로 요약해 주세요.'))
        self.assertFalse(audit.committed_request('What is the price of a 3-day pass?'))
        self.assertFalse(courtesy_text('ㅋ'*150+'내용이있는문장'))
        self.assertTrue(courtesy_text('ㅋ'*151))

    def test_interrupted_checkpoint_write_keeps_authoritative_previous_log(self):
        class Serialization:
            @staticmethod
            def save(value,path):
                path.write_text(json.dumps(value),encoding='utf-8')
                if value.get('simulate_crash'):raise RuntimeError('synthetic interrupted write')
            @staticmethod
            def load(path,**kwargs):return json.loads(path.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'resume.pt'
            state={'log':{'manifest_sha256':'fixture-A','last_step':400},'next_step':400}
            fit.save_resume(Serialization,path,state)
            with self.assertRaises(RuntimeError):
                fit.save_resume(Serialization,path,{'simulate_crash':True,'log':{'last_step':500}})
            recovered=fit.load_resume(Serialization,path,{'manifest_sha256':'fixture-A'})
            self.assertEqual(recovered['log']['last_step'],400)
            with self.assertRaises(AssertionError):fit.load_resume(Serialization,path,{'manifest_sha256':'fixture-B'})

    def test_distinct_source_ids_cannot_bypass_input_repeat_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);private=root/'private';private.mkdir()
            previous=fit.OUT,fit.PRIVATE
            fit.OUT,fit.PRIVATE=root,private
            try:
                write(root/'replay-audit.json',{'complete':True})
                for name in ('replay-save','replay-recall'):jsonl(private/(name+'.jsonl'),[])
                pairs=[]
                for pid,label,first in [('id1','newer_value','value input'),('id2','newer_value','value input'),
                                        ('id3','same_task','conflicting input'),('id4','throwaway','conflicting input')]:
                    pairs.append({'pair_id':pid,'source':'taskmaster','language':'English','synthetic':False,
                        'split':'train','first':first,'second':'synthetic previous exchange','label':label})
                result=fit.training_rows([],pairs)
                self.assertEqual(len(result),1)
                self.assertEqual(result[0]['target'],0)
                self.assertEqual(result[0]['provenance_id'],'id1')
            finally:fit.OUT,fit.PRIVATE=previous

    def test_all_relations_covered_without_group_or_exchange_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            private=root/'private';private.mkdir()
            (private/'wildchat-native-mixed.jsonl').write_text('',encoding='utf-8')
            previous=audit.OUT,audit.PRIVATE,audit.PILOT
            audit.OUT,audit.PRIVATE,audit.PILOT=root,private,root
            try:
                units={};pairs=[];heldout_ids=set()
                for lang,source in [('English','taskmaster'),('Korean','aihub_daily')]:
                    for label in audit.LABELS:
                        for i in range(57):
                            split='train' if i<55 else ('taskmaster_heldout' if lang=='English' else 'aihub_heldout')
                            group=f'{source}-{label}-{i}'
                            for role in ('old','new'):
                                uid=group+'-'+role
                                units[uid]={'id':uid,'source':source,'domain':source,'group_sha256':group,
                                    'split':split,'language':lang,'exchange_sha256':uid}
                                if i>=55:heldout_ids.add(uid)
                            pairs.append({'pair_id':group,'new':group+'-new','existing':group+'-old',
                                'source':source,'split':split,'language':lang,'label':label})
                            if i<55:
                                uid=group+'-unused-courtesy'
                                units[uid]={'id':uid,'source':source,'domain':source,'group_sha256':group,
                                    'split':split,'language':lang,'exchange_sha256':'common-synthetic-courtesy'}
                            if lang=='English' and label=='newer_value' and i==54:
                                for extra in range(20):
                                    uid=group+'-large-group-'+str(extra)
                                    units[uid]={'id':uid,'source':source,'domain':source,'group_sha256':group,
                                        'split':split,'language':lang,'exchange_sha256':uid}
                kept,_,_=audit.selection_topup(pairs,[],units)
                counts=collections.Counter(p['language']+'/'+p['label'] for p in kept if p['split']=='selection_dev')
                for lang in ('English','Korean'):
                    for label in audit.LABELS:self.assertGreaterEqual(counts[lang+'/'+label],50)
                self.assertTrue(all(units[uid]['split'].endswith('_heldout') for uid in heldout_ids))
                groups=collections.defaultdict(set);signatures=collections.defaultdict(set)
                for u in units.values():
                    groups[(u['source'],u['group_sha256'])].add(u['split'])
                    signatures[u['exchange_sha256']].add(u['split'])
                self.assertTrue(all(len(v)==1 for v in groups.values()))
                self.assertTrue(all(len(v)==1 for v in signatures.values()))
                self.assertTrue(all(p['split']==units[p['new']]['split']==units[p['existing']]['split'] for p in kept))
                self.assertEqual(units['taskmaster-newer_value-54-new']['split'],'train')
            finally:audit.OUT,audit.PRIVATE,audit.PILOT=previous


if __name__=='__main__':unittest.main()
