"""Replay, baseline reuse and snapshot immutability checks."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from test_core import example_episode


class LifecycleTests(unittest.TestCase):
    def test_replay_resume_preserves_next_sample(self):
        from common import Replay, capture_rng, restore_rng
        replay=Replay(3)
        for i in range(5):
            ep=example_episode();ep['identity']=i;replay.add(ep)
        self.assertEqual([e['identity'] for e in replay.episodes],[2,3,4])
        state=copy.deepcopy(replay.state_dict());rng=capture_rng()
        expected=[e['identity'] for e in replay.sample(2)]
        clone=Replay(3);clone.load_state_dict(state);restore_rng(rng)
        self.assertEqual(expected,[e['identity'] for e in clone.sample(2)])

    def test_baseline_registration_never_trains_and_detects_protocol_change(self):
        from common import baseline_compatibility
        config=dict(training={'mode':'single','seed':0,'networks':[{'name':'grid_network_5_5','workers':6}]},
                    validation={'seeds':[2000],'interval':50},evaluation={'seeds':[1000],'checkpoint':'old'})
        baseline={'config':config,'smoke':False}
        self.assertTrue(baseline_compatibility(config,baseline)['compatible'])
        changed=copy.deepcopy(config);changed['validation']['seeds']=[2100]
        self.assertFalse(baseline_compatibility(changed,baseline)['compatible'])

    def test_round_rollback_discards_only_uncommitted_records(self):
        from common import rollback_jsonl, append_jsonl
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'training.jsonl'
            for i in range(1,5):append_jsonl(path,dict(round=i))
            rollback_jsonl(path,2)
            self.assertEqual([json.loads(x)['round'] for x in path.read_text().splitlines()],[1,2])


if __name__=='__main__':unittest.main()
