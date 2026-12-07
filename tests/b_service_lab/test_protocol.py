import copy,importlib.util
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('b_protocol_test',HERE/'common.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ProtocolTests(unittest.TestCase):
    def config(self):return m.read(m.REFERENCE/'protocol.json')['config']
    def test_validation_seeds_order_and_actor_settings_are_never_silently_ignored(self):
        a=self.config()
        for change in ['aes','advanced_vae','early_stopping','validation']:
            b=copy.deepcopy(a)
            if change in ('aes','advanced_vae'):b[change]=True
            elif change=='early_stopping':b[change]['enabled']=True
            else:b[change]['seeds']=list(reversed(b[change]['seeds']))
            self.assertNotEqual(m.protocol_fields(a),m.protocol_fields(b),change)
    def test_checkpoint_path_and_requested_round_budget_may_differ(self):
        a=self.config();b=copy.deepcopy(a);b['evaluation']['checkpoint']='new.pkl';b['max_episodes']=1500
        self.assertEqual(m.protocol_fields(a),m.protocol_fields(b))
    def test_reconstruction_cannot_claim_to_launch_or_overwrite_original_b(self):
        self.assertEqual(m.select_methods(['b_service']),['b_service'])
        for names in [['b'],['unicorn'],['b_service','b']]:
            with self.assertRaises(ValueError):m.select_methods(names)
if __name__=='__main__':unittest.main()
