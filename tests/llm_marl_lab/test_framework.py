"""Lifecycle behavior: no simulator, baseline training or shared process state."""
import copy
import json
from pathlib import Path
import tempfile
import unittest


class FrameworkTests(unittest.TestCase):
    def test_official_protocol_rejects_greedy_actor_override(self):
        from common import prepare,HERE
        with self.assertRaisesRegex(ValueError,'categorical'):
            prepare(HERE/'results/unused-study',Path('/unused-baseline'),0,'cpu',
                    options={'deterministic_eval':True})

    def test_arbitrary_endpoints_do_not_add_model_selection_opportunities(self):
        from common import is_selection_round
        p={'config':{'validation':{'interval':50}}}
        self.assertTrue(is_selection_round(50,p));self.assertTrue(is_selection_round(100,p))
        self.assertFalse(is_selection_round(51,p))
        p['config']['max_episodes']=125
        self.assertTrue(is_selection_round(125,p))
        self.assertFalse(is_selection_round(124,p))

    def test_actual_engine_lease_blocks_other_engine_and_orphan_worker_writes(self):
        import fcntl
        from common import engine_lease
        with tempfile.TemporaryDirectory() as folder:
            case=Path(folder)
            with engine_lease(case):
                with self.assertRaises(RuntimeError):
                    with engine_lease(case):pass
            # A surviving Worker keeps its I/O lease after the engine dies.
            with (case/'worker_io.lock').open('a+') as worker:
                fcntl.flock(worker,fcntl.LOCK_SH|fcntl.LOCK_NB)
                with self.assertRaises(RuntimeError):
                    with engine_lease(case):pass

    def test_method_selection_rejects_duplicates_unknown_and_more_than_four(self):
        import common
        self.assertEqual(common.validate_methods(['sable', 'maicc']), ['sable', 'maicc'])
        for names in ([], ['unicorn'], ['sable', 'sable'], list(common.METHODS)):
            with self.assertRaises(ValueError): common.validate_methods(names)

    def test_dataset_split_cannot_include_model_selection_or_test_seeds(self):
        from common import validate_dataset_manifest
        p={'config':{'validation':{'seeds':[2000]},'evaluation':{'seeds':[1000]}},'smoke':False}
        d={'smoke':False,'train_seeds':[39000,39001], 'holdout_seeds':[39002],
           'network':'grid_network_5_5','horizon':3600}
        validate_dataset_manifest(d,p)
        for key,value in [('train_seeds',[2000]),('holdout_seeds',[1000]),('holdout_seeds',[39000])]:
            changed=copy.deepcopy(d);changed[key]=value
            with self.assertRaises(ValueError):validate_dataset_manifest(changed,p)

    def test_time_limit_bootstrap_remains_nonterminal(self):
        from common import discount_factors
        self.assertAlmostEqual(discount_factors([15.,30.],[False,True],.95)[0],.95)
        self.assertEqual(discount_factors([15.,30.],[False,True],.95)[1],0.)

    def test_dataset_fingerprint_refuses_changed_episode(self):
        from common import dataset_fingerprint, write
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'train.pt').write_bytes(b'original')
            write(root/'manifest.json',dict(files={'train.pt':'wrong'}))
            with self.assertRaises(ValueError):dataset_fingerprint(root)

    def test_partial_round_log_rollback_never_changes_committed_data(self):
        from common import append_jsonl,rollback_jsonl
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'records.jsonl'
            for i in range(1,4):append_jsonl(p,{'round':i,'loss':i})
            with p.open('a') as f:f.write('{incomplete')
            rollback_jsonl(p,2)
            self.assertEqual([json.loads(l)['round'] for l in p.read_text().splitlines()],[1,2])


if __name__=='__main__':unittest.main()
