"""Policy execution and native model-selection contracts, without SUMO."""
import ast
import copy
import math
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
import json
import numpy as np
import torch
from test_async import fixture


class ProtocolTests(unittest.TestCase):
    def test_acac_evaluation_samples_legal_policy_and_repeats_with_same_seed(self):
        from async_learner import ACACLearner
        spec, frame = fixture()
        learner = ACACLearner(spec, {'seed': 4})
        with torch.no_grad():
            for parameter in learner.model.parameters(): parameter.zero_()
        frame.valid[:, :] = False
        frame.valid[:, [1, 5]] = True
        def sequence(seed):
            learner.generator.manual_seed(seed)
            return np.stack([learner.act(frame, evaluate=True)[0] for _ in range(32)])
        first = sequence(2026)
        np.testing.assert_array_equal(first, sequence(2026))
        self.assertEqual(set(first.ravel()), {1, 5})
        self.assertFalse(np.array_equal(first, sequence(21)))

    def test_only_native_validation_boundaries_can_select_best(self):
        from common import is_selection_round
        p = {'config': {'max_episodes': 125, 'validation': {'interval': 50}}}
        self.assertTrue(is_selection_round(50, p))
        self.assertTrue(is_selection_round(125, p))
        self.assertFalse(is_selection_round(51, p))
        self.assertFalse(is_selection_round(1, p))

    def test_selection_score_matches_original_including_missing_seed_rejection(self):
        from common import selection_score
        # Execute only the original pure scoring function, without importing Ray.
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / 'training.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validation_score')
        namespace = {'math': math}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'native_score', 'exec'), namespace)
        p = {'config': {'training': {'networks': [{'name': 'grid_network_5_5'}]},
                        'validation': {'seeds': [2000, 2100]}}}
        report = {'network': 'grid_network_5_5', 'episodes': [
            {'seed': 2000, 'completed_vehicles': 8, 'ATT': 300.},
            {'seed': 2100, 'completed_vehicles': 4, 'ATT': 500.}]}
        for changed in (report, {**report, 'episodes': [report['episodes'][0],
                        {**report['episodes'][1], 'completed_vehicles': 0}]}):
            expected, _ = namespace['validation_score'](changed, [2000, 2100], ['grid_network_5_5'])
            self.assertEqual(selection_score(changed, p), expected)
        for changed in ({**report, 'episodes': report['episodes'][:1]},
                        {**report, 'episodes': report['episodes'][::-1]},
                        {**report, 'network': 'wrong'}):
            with self.assertRaises(ValueError): selection_score(changed, p)

    def test_private_evaluation_stream_is_reset_once_not_per_traffic_seed(self):
        from worker import reset_evaluation_seed, policy_selection
        from async_learner import ACACLearner
        spec, frame = fixture()
        learner = ACACLearner(spec, {'seed': 11})
        reset_evaluation_seed(learner, 2026)
        first = [learner.act(frame, evaluate=True)[0] for _ in range(4)]
        reset_evaluation_seed(learner, 2026)
        second = [learner.act(frame, evaluate=True)[0] for _ in range(4)]
        np.testing.assert_array_equal(first, second)
        self.assertIn('categorical', policy_selection('acac'))
        self.assertIn('greedy', policy_selection('spectra'))
        self.assertIn('categorical', policy_selection('mosdt'))

    def test_evaluator_seeds_once_preserves_seed_order_and_persists_policy_metadata(self):
        import worker
        seen=[]
        class Policy:
            device='cpu'
            def __init__(self):self.generator=torch.Generator();self.resets=0;self.draws=[]
            def reset_sampling_seed(self,seed):self.generator.manual_seed(seed);self.resets+=1
            def act(self,*args,**kwargs):
                value=int(torch.randint(100000,(1,),generator=self.generator))
                self.draws.append(value)
                return np.array([value]),None,{}
        class Environment:
            def __init__(self,output,network,index,method,horizon,evaluate):
                seen.append(('horizon',horizon,evaluate))
                self.run=SimpleNamespace(data=Path(output)/'data');self.run.data.mkdir()
                self.env=SimpleNamespace(collect_trip_data=lambda:None,traffic_data=[{'t':15}],trip_data=[])
            def reset(self,seed,round_number):
                seen.append(('seed',seed,round_number));self.steps=0;return {},None
            def step(self,actions):
                self.steps+=1;return {},None,self.steps==2,15,[]
            def finish(self):return {}
            def close(self):pass
        class Report:
            def __init__(self,run,network,interval):self.rows=[];self.network=network
            def add_episode(self,traffic,trips,index,seed):
                self.rows.append({'seed':seed,'completed_vehicles':1,'ATT':100.,'simulation_seconds':3600})
            def save(self):return {'network':self.network,'episodes':self.rows}
        p={'config':{'training':{'networks':[{'name':'grid_network_5_5'}]},
                     'validation':{'seeds':[2100,2000],'policy_seed':2026,'max_steps':3600}}}
        policy=Policy()
        expected=torch.randint(100000,(4,),generator=torch.Generator().manual_seed(2026)).tolist()
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'TrafficEnv',Environment),patch.dict(
                'sys.modules',{'evaluation_metrics':SimpleNamespace(EvaluationReport=Report,TRIP_COLUMNS=[])}):
            worker.evaluate_model(policy,'acac',{},p,folder)
            saved=json.loads((Path(folder)/'data/metrics.json').read_text())
        self.assertEqual(seen,[('horizon',3600,True),('seed',2100,0),('seed',2000,1)])
        self.assertEqual(policy.resets,1)
        self.assertEqual(policy.draws,expected)
        self.assertEqual(saved['policy_seed'],2026)
        self.assertEqual(saved['num_seeds'],2)
        self.assertIn('categorical',saved['policy_selection'])


if __name__ == '__main__': unittest.main()
