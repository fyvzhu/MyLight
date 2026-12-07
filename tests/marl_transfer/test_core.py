"""Numerical/contract checks, independent of SUMO and user training."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def example_episode(n=3, m=4, a=3, steps=4, terminal=False):
    rng = np.random.RandomState(71)
    phase = rng.choice([0., .5, 1.], (n,a,m)).astype('float32')
    valid = np.ones((n,a), bool); valid[-1,-1] = False
    frames = [dict(obs=rng.rand(n,m,8).astype('float32'), phase=phase.copy(),
                   valid=valid.copy(), move_valid=np.ones((n,m),bool),
                   adj=(np.ones((n,n))-np.eye(n)).astype('float32'),
                   context=np.zeros((n,4),np.float32)) for _ in range(steps+1)]
    return dict(frames=frames, actions=np.zeros((steps,n),np.int64),
                rewards=-rng.rand(steps,n).astype('float32'),
                terminated=np.array([False]*(steps-1)+[terminal]),
                dt=np.full(steps,15.,np.float32), infos=[{} for _ in range(steps)])


class CoreTests(unittest.TestCase):
    def test_framework_is_implemented(self):
        self.assertIsNotNone(importlib.util.find_spec('spectra'), 'SPECTra learner missing')

    def test_spectra_legal_actions_and_complete_restore(self):
        from spectra import Learner
        torch.set_num_threads(1); torch.manual_seed(9)
        spec=dict(n_agents=3,n_movements=4,n_actions=3,feature_dim=8,hidden_dim=16)
        cfg=dict(hidden_dim=16,lr=.001,gamma=.95,target_interval=2,grad_clip=10.)
        learner=Learner(spec,cfg); ep=example_episode()
        actions,_,_=learner.act(ep['frames'][0],epsilon=1.)
        self.assertTrue(ep['frames'][0]['valid'][np.arange(3),actions].all())
        before=copy.deepcopy(learner.state_dict())
        metrics=learner.learn([ep]); self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(any(not torch.equal(v,learner.net.state_dict()[k]) for k,v in before['net'].items()))
        saved=copy.deepcopy(learner.state_dict()); clone=Learner(spec,cfg); clone.load_state_dict(saved)
        one=learner.learn([ep]); two=clone.learn([ep])
        self.assertEqual(one,two)
        for k,v in learner.net.state_dict().items():self.assertTrue(torch.equal(v,clone.net.state_dict()[k]),k)

    def test_padding_does_not_affect_spectra(self):
        from spectra import Learner
        learner=Learner(dict(n_agents=3,n_movements=4,n_actions=3,hidden_dim=16),dict(hidden_dim=16))
        f=example_episode()['frames'][0]; f['move_valid'][:,-1]=False
        modified=copy.deepcopy(f); modified['obs'][:,-1]=1e5
        with torch.no_grad():
            q1,_=learner.net.frame(f); q2,_=learner.net.frame(modified)
        self.assertTrue(torch.equal(q1,q2))

    def test_spectra_set_attention_mixer_is_trained_and_permutation_invariant(self):
        from spectra import Learner
        learner=Learner(dict(n_agents=3,n_movements=4,n_actions=3,hidden_dim=16),dict(hidden_dim=16))
        self.assertTrue(hasattr(learner.mixer,'set_attention'),'SPECTra needs its set-attention hypernetwork')
        ep=example_episode();learner.learn([ep])
        self.assertGreater(float(learner.mixer.set_attention.in_proj_weight.grad.norm()),0.)
        frame=ep['frames'][0];order=np.array([2,0,1]);permuted={}
        for k,v in frame.items():permuted[k]=v[order][:,order] if k=='adj' else v[order]
        q=torch.tensor([[.2,.5,-.1]])
        self.assertTrue(torch.allclose(learner.mixer(q,[frame]),learner.mixer(q[:,order],[permuted]),atol=1e-6))


if __name__=='__main__':unittest.main()
