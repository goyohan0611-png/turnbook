"""Frozen selection and exact-content leakage checks for targeted training."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).parents[1]))
import librarian_round5_targeted as m


class TargetedRegression(unittest.TestCase):
    def pair(self):
        return {'id':'different-id','keys':['conversation-C'],
                'existing':{'exchange_sha256':'old'},'new':{'exchange_sha256':'new'}}

    def test_transitive_gold_component_and_exact_selection_exchange(self):
        graph=m.base.Components()
        graph.union('conversation-A','raw-IP-1')
        graph.union('conversation-B','raw-IP-1','raw-IP-2')
        graph.union('conversation-C','raw-IP-2')
        p=self.pair()
        self.assertFalse(m.allowed(p,graph,{graph.find('conversation-A')},set(),set()))
        self.assertFalse(m.allowed(p,graph,set(),{'old'},set()))
        self.assertFalse(m.allowed(p,graph,set(),{'new'},set()))
        self.assertFalse(m.allowed(p,graph,set(),set(),{m.pair_fingerprint(p)}))
        self.assertTrue(m.allowed(p,graph,set(),set(),set()))

    def test_span_retention_does_not_count_larger_number_or_word(self):
        self.assertFalse(m.has_span('a table for 12 people','2'))
        self.assertFalse(m.has_span('the northwest area','west'))
        self.assertTrue(m.has_span('a table for 2 people','2'))
        self.assertTrue(m.has_span('서울에서 출발','서울'))

    def test_blind_payload_omits_existing_labels_and_slot_answers(self):
        p={'id':'x','source':'wos','labels':{'supersedes':True},'mined_by':'cue',
           'slot_evidence':{'old_values':['hidden-old'],'new_values':['hidden-new']},
           'existing':{'user':'quoted old','assistant':'answer','dst_state':{'secret':'hidden-old'}},
           'new':{'user':'quoted new','assistant':'answer','dst_state':{'secret':'hidden-new'}}}
        serialized=m.json.dumps(m.base.payload(p,'C'))
        self.assertNotIn('hidden-',serialized)
        self.assertNotIn('supersedes',serialized)
        self.assertNotIn('mined_by',serialized)
        self.assertIn('quoted old',serialized)
        self.assertIn('quoted new',serialized)

    def test_oasst_sibling_answers_do_not_share_tokenizer_cache_identity(self):
        def pair(suffix):
            return {'id':suffix,'source':'oasst2',
                'existing':{'id':'same-parent','exchange_sha256':'old','user':'question','assistant':'old answer'},
                'new':{'id':'shared-prompter','exchange_sha256':suffix,'user':'followup','assistant':suffix}}
        seq=[pair('answer-one'),pair('answer-two')]
        before=[m.base.payload(p,'A') for p in seq]
        m.qualify_unit_ids(seq)
        self.assertNotEqual(seq[0]['new']['id'],seq[1]['new']['id'])
        self.assertEqual(seq[0]['existing']['id'],seq[1]['existing']['id'])
        self.assertEqual(before,[m.base.payload(p,'A') for p in seq])
        self.assertEqual(m.qualify_unit_ids(seq),0)


if __name__=='__main__':unittest.main()
