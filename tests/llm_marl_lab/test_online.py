"""Behavior tests: legal native execution, PPO likelihoods, mechanisms and resume."""
import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import unittest
import torch

sys.path.insert(0, str(Path(__file__).parent))
torch.set_num_threads(1)


def frame(t=0):
    obs = np.zeros((2, 3, 8), np.float32)
    obs[:, :, 1] = [[1+t, 2, 0], [3, 1+t, 0]]
    obs[:, :, 2] = 0.25
    return dict(obs=obs, phase=np.array([[[1,0,0],[0,1,0],[0,0,0]]]*2,np.float32),
                valid=np.array([[1,1,0],[1,1,0]],bool), move_valid=np.array([[1,1,0]]*2,bool),
                adj=np.array([[0,1],[1,0]],np.float32), context=np.zeros((2,4),np.float32),
                int_attr=np.ones((2,3,4),np.float32),
                neighbor_owner=np.array([[1,-1,-2],[0,-1,-2]]),
                neighbor_activation=np.array([[[1,0,0],[0,0,0],[0,0,0]]]*2,np.float32),
                traffic_global=np.array([10, t, 2,0, t*10,t*2],np.float32))


SPEC=dict(n_agents=2,n_movements=3,n_actions=3,feature_dim=8,int_attr_dim=4,hidden_dim=16)
CONFIG=dict(ppo_epochs=1,chunk_size=2,preference_epochs=2,segment_length=2)


def cls(name):
    assert importlib.util.find_spec('online') is not None, 'online learners have not been implemented'
    return getattr(importlib.import_module('online'),name)


def episodes(learner):
    result=[]
    for e in range(2):
        fs=[frame(t+e) for t in range(4)]
        actions=[]; infos=[]; memory=None
        for f in fs[:-1]:
            a,memory,info=learner.act(f,memory)
            actions.append(a); infos.append(info)
        result.append(dict(frames=fs,actions=np.array(actions), rewards=np.array([[-1.,-2.],[-2.,-1.],[-1.,-1.]]),
                           infos=infos,dt=np.array([20.,20.,20.]),terminated=np.array([False,False,True])))
    return result


def test_native_learning_is_finite_and_restores_all_state(name):
    torch.manual_seed(17)
    learner=cls(name)(SPEC,CONFIG)
    eps=episodes(learner)
    before=copy.deepcopy(learner.state_dict())
    metrics=learner.learn(eps)
    assert metrics and all(np.isfinite(x) for x in metrics.values())
    assert abs(metrics['initial_ratio_mean']-1)<1e-5
    assert metrics['actor_prediction_grad_norm']>0
    assert metrics['actor_kl_grad_norm']>0
    assert metrics['actor_grad_norm']>0
    assert metrics['critic_grad_norm']>0
    restored=cls(name)(SPEC,CONFIG)
    restored.load_state_dict(learner.state_dict())
    torch.manual_seed(33); a,_,info=learner.act(frame(),evaluate=True)
    torch.manual_seed(33); b,_,other=restored.act(frame(),evaluate=True)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(info['policy_probs'],other['policy_probs'])
    assert restored.state_dict()['updates']==1
    assert before['updates']==0
    # Optimizers and mechanism-specific parameter updates must survive resume.
    assert learner.state_dict()['actor_optimizer']['state']
    if name=='MOSDTLearner':
        assert metrics['teacher_grad_norm']>0 and metrics['teacher_value_grad_norm']>0
    if name=='CGRPALearner':
        assert metrics['joint_q_grad_norm']>0 and metrics['counterfactual_candidates']==4
    if name=='MAGPIELearner':
        assert metrics['reward_grad_norm']>0 and metrics['preference_pairs']>0


def test_student_actor_is_legal_and_has_no_privileged_input(name):
    learner=cls(name)(SPEC,CONFIG)
    f=frame(); g=copy.deepcopy(f)
    g['adj']*=0; g['context']+=300; g['traffic_global']+=1000
    g['obs'][1]+=100
    torch.manual_seed(8); _,_,i=learner.act(f,evaluate=True)
    torch.manual_seed(8); a,_,j=learner.act(g,evaluate=True)
    assert (a<2).all()
    np.testing.assert_allclose(i['policy_probs'][0],j['policy_probs'][0],atol=1e-6)
    assert (np.array(i['policy_probs'])[:,2]==0).all()


def test_counterfactual_keeps_other_actions_and_uses_policy_expectation():
    learner=cls('CGRPALearner')(SPEC,CONFIG)
    # Hand-checked Q(a0,a1)=2*a0+3*a1+5*a0*a1, selected (1,0).
    actions=torch.tensor([1,0]); probs=torch.tensor([[.25,.75,0.],[.6,.4,0.]])
    def q(a):
        return 2*a[0].float()+3*a[1].float()+5*a[0]*a[1]
    cf,_,count=learner.enumerate_counterfactual(q,actions,probs,torch.tensor(frame()['valid']))
    torch.testing.assert_close(cf,torch.tensor([.5,-3.2]))
    assert count==4


def test_delayed_preferences_penalize_pending_and_downstream_queues():
    learner=cls('MAGPIELearner')(SPEC,CONFIG)
    a=frame(); b=copy.deepcopy(a); b['traffic_global'][2]=40
    c=copy.deepcopy(a); c['obs'][1,:,2]=20
    clean=learner.consequence_score(a,a)
    pending=learner.consequence_score(a,b)
    blocked=learner.consequence_score(a,c)
    assert (pending<clean).all()
    assert (blocked<clean).any()


def test_native_geometry_and_explicit_neighbor_ownership():
    import native_policy
    f=frame()
    v=native_policy.neighbor_vector({k:torch.as_tensor(v) for k,v in f.items()},torch.tensor([0,1]))
    torch.testing.assert_close(v,torch.tensor([[0.,1.,0.],[1.,1.,0.]]))
    learner=cls('CGRPALearner')(SPEC,CONFIG)
    del f['int_attr']
    with unittest.TestCase().assertRaisesRegex(ValueError,'int_attr'):
        learner.act(f)


class TestOnline(unittest.TestCase):
    def test_learning_restore(self):
        for name in ('MOSDTLearner','CGRPALearner','MAGPIELearner'):
            with self.subTest(name=name):
                test_native_learning_is_finite_and_restores_all_state(name)

    def test_legal_local_student(self):
        for name in ('MOSDTLearner','CGRPALearner','MAGPIELearner'):
            with self.subTest(name=name):
                test_student_actor_is_legal_and_has_no_privileged_input(name)

    def test_counterfactual(self):
        test_counterfactual_keeps_other_actions_and_uses_policy_expectation()

    def test_delayed_preference(self):
        test_delayed_preferences_penalize_pending_and_downstream_queues()

    def test_geometry(self):
        test_native_geometry_and_explicit_neighbor_ownership()

    def test_optimizer_and_mechanism_resume_match_next_update(self):
        def equal(a,b):
            if torch.is_tensor(a):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            elif isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k in a: equal(a[k],b[k])
            elif isinstance(a,(list,tuple)):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b): equal(x,y)
            else:
                self.assertEqual(a,b)
        for name in ('MOSDTLearner','CGRPALearner','MAGPIELearner'):
            with self.subTest(name=name):
                a=cls(name)(SPEC,CONFIG)
                a.learn(episodes(a))
                fresh=episodes(a)
                b=cls(name)(SPEC,CONFIG)
                b.load_state_dict(a.state_dict())
                torch.manual_seed(74); ma=a.learn(fresh)
                torch.manual_seed(74); mb=b.learn(fresh)
                equal(a.state_dict(),b.state_dict())
                self.assertEqual(ma,mb)
                self.assertEqual(ma['policy_optimizer_steps'],1.)
                self.assertEqual(ma['critic_optimizer_steps'],1.)

    def test_evaluation_samples_and_deterministic_override(self):
        learner=cls('CGRPALearner')(SPEC,CONFIG)
        first=[]
        for seed in range(16):
            torch.manual_seed(seed)
            actions,_,_=learner.act(frame(),evaluate=True)
            first.append(tuple(actions))
        self.assertGreater(len(set(first)),1)
        learner.config['deterministic_eval']=True
        torch.manual_seed(12)
        actions,_,info=learner.act(frame(),evaluate=True)
        np.testing.assert_array_equal(actions,np.argmax(info['policy_probs'],axis=-1))

    def test_zero_preference_mix_preserves_native_local_reward(self):
        from online import _Metrics
        learner=cls('MAGPIELearner')(SPEC,dict(CONFIG,preference_mix=0.))
        data=episodes(learner)
        rewards=learner._reward_batches(data,_Metrics())
        np.testing.assert_allclose(rewards[0].cpu().numpy(),np.array([[-1.,-2.],[-2.,-1.],[-1.,-1.]]))

    def test_epsilon_mixture_has_exact_behavior_likelihood(self):
        learner=cls('CGRPALearner')(SPEC,CONFIG)
        actions,_,info=learner.act(frame(),epsilon=.4)
        expected=.6*info['policy_probs']+np.array([[.2,.2,0.],[.2,.2,0.]])
        np.testing.assert_allclose(info['behavior_probs'],expected,rtol=1e-6)
        np.testing.assert_allclose(info['logprob'],np.log(expected[np.arange(2),actions]),rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cpu_rollout_cuda_update_ratio(self):
        cpu_learner=cls('CGRPALearner')(SPEC,CONFIG,'cpu')
        data=episodes(cpu_learner)
        gpu_learner=cls('CGRPALearner')(SPEC,CONFIG,'cuda')
        gpu_learner.load_state_dict(cpu_learner.state_dict())
        metrics=gpu_learner.learn(data)
        self.assertLess(metrics['initial_ratio_max_error'],2e-5)


if __name__=='__main__':
    unittest.main()
