"""Whole-group leakage regression, with repo and raw-IP transitive edges."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('round5',Path(__file__).parents[1]/'librarian_round5_data.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class SplitRegression(unittest.TestCase):
    def test_transitive_groups_both_endpoints_and_content_cannot_leak(self):
        g=m.Components()
        g.union('conversation-A','raw-IP-1')
        g.union('conversation-B','raw-IP-1','raw-IP-2')
        g.union('conversation-C','raw-IP-2')
        g.union('trajectory-X','repository-1')
        g.union('trajectory-Y','repository-1')
        self.assertEqual(g.find('conversation-A'),g.find('conversation-C'))
        self.assertEqual(g.find('trajectory-X'),g.find('trajectory-Y'))
        legacy={'source':'wildchat','group_sha256':'bucket-hash','history':'old-conversation'}
        self.assertIn('wildchat:raw:bucket-hash',m.unit_keys(legacy))
        def pair(component,a,b):
            return {'component_ids':[g.find(component)],'existing':{'exchange_sha256':a},'new':{'exchange_sha256':b}}
        train=pair('conversation-A','a','b');gold=pair('conversation-C','c','d')
        with self.assertRaisesRegex(AssertionError,'SOURCE_COMPONENT_OVERLAP'):
            m.overlap_check({'train':[train],'gold':[gold]})
        with self.assertRaisesRegex(AssertionError,'HISTORICAL_TRAIN_SELECTION_OVERLAP'):
            m.overlap_check({'gold':[gold]},[g.find('raw-IP-1')])
        # Even different provenance must not hide a duplicate old OR new exchange.
        with self.assertRaisesRegex(AssertionError,'EXCHANGE_OVERLAP'):
            m.overlap_check({'train':[train],'gold':[pair('repository-1','b','z')]})
        with self.assertRaisesRegex(AssertionError,'SOURCE_COMPONENT_OVERLAP'):
            m.overlap_check({'train':[pair('trajectory-X','e','f')],'selection':[pair('trajectory-Y','g','h')]})
        self.assertTrue(m.overlap_check({'gold':[train,gold]})['passed'])


if __name__=='__main__':unittest.main()
