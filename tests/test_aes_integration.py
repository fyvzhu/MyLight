"""AES regression tests; formal code never imports tests or reference folders."""
import copy
from contextlib import ExitStack
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tests/production_aes_checks';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT))
from aes import AdaptiveEntropy,DEFAULT_CONFIG,rollout_td,validate_config
from parameters import AES_PARAMS,NETWORK_PARAMS,TRAIN_PARAMS
from models.Unicorn import Unicorn
from model_io import capture_rng,restore_rng,weights_snapshot,evaluation_model,atomic_save,load_weights
import driver_unicorn as driver
import training
torch.set_num_threads(1)


def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b),'Tensor differs'
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def before_module(file,name):
    sources=OUT/'before_sources.json'
    if sources.exists():text=json.loads(sources.read_text())[file]
    else:text=subprocess.check_output(['git','show',f'27f1339:{file}'],cwd=ROOT,text=True)
    module=types.ModuleType(name);sys.modules[name]=module
    exec(compile(text,file,'exec'),module.__dict__)
    return module


def batch(model,clipping):
    t,n=4,model.agent_dim*TRAIN_PARAMS.NUM_META_AGENTS
    obs=torch.randn(t,n,12,8);phase=torch.randint(0,2,(t,n,5,12)).float()
    attr=torch.randn(t,n,5,55);mask=torch.zeros(t,n,5);mask[:,::2,3:]=1
    neighbor=torch.randn(t,n,12)
    with torch.no_grad():
        policy=model(obs,phase,attr,mask,None,TRAIN_PARAMS.NUM_META_AGENTS)[0]
        dist=torch.distributions.Categorical(policy);actions=dist.sample();logp=dist.log_prob(actions)
    data=[obs,actions,logp,mask,phase,attr,torch.randn_like(obs),neighbor,torch.randn(t,n),-torch.rand(t,n)*20]
    if model.ppo_variant=='disppo':
        from disppo import distributional_gae
        with torch.no_grad():q=model.forward_v(obs,phase,attr,mask,None,neighbor,TRAIN_PARAMS.NUM_META_AGENTS)[0]
        data[8],data[9]=distributional_gae(-torch.rand(t,n),q,torch.zeros_like(q[-1]),.95,.95)
        data.append(q)
    if clipping=='dppo_full_tv':data.append(policy)
    return data


class AESChecks(unittest.TestCase):
    def test_01_reference_formula_and_state_resume(self):
        path=ROOT.parent/'参考代码/AES改进/AES-main/cleanrl/cleanrl/aes.py'
        c=DEFAULT_CONFIG
        author_scheduler=None
        if path.is_file():
            spec=importlib.util.spec_from_file_location('aes_author',path)
            author=importlib.util.module_from_spec(spec);sys.modules[spec.name]=author;spec.loader.exec_module(author)
            author_scheduler=author.AESScheduler(author.AESConfig(q=c['q'],beta=c['ema_decay'],kappa=c['kappa'],lambda_min=c['minimum'],lambda_max=c['maximum']))
        actual=AdaptiveEntropy(c)
        # Independent closed-form EMA weights also work without an external checkout.
        samples, means = [], []
        beta = c['ema_decay']
        for value in [1.,4.,.1,9.,0.]:
            td=torch.tensor([[value,-2*value],[value/3,0.]])
            actual.begin_batch(td)
            for _ in range(6):
                samples.append(float(torch.quantile(td.abs(), c['q'])))
                weighted = sum(v * beta**i for i, v in enumerate(reversed(samples[1:])))
                means.append(samples[0] * beta**(len(samples)-1) + (1-beta) * weighted)
                expected = c['kappa'] * math.sqrt(sum(means) / len(means))
                coefficient = actual.coefficient(torch.tensor(1.))
                self.assertAlmostEqual(coefficient, min(c['maximum'], max(c['minimum'], expected)), places=12)
                if author_scheduler is not None:
                    self.assertEqual(coefficient, author_scheduler.update(td))
        restored=AdaptiveEntropy(c);restored.load_state_dict(actual.state_dict())
        for s in (actual,restored):s.begin_batch(torch.ones(3,6)*3)
        for _ in range(6):self.assertEqual(actual.coefficient(torch.tensor(.3)),restored.coefficient(torch.tensor(.3)))
        equal(actual.state_dict(),restored.state_dict())
        self.assertEqual(actual.diagnostics(6)['ActorSteps'],36)
        with self.assertRaises(ValueError):restored.load_state_dict(None)

    def test_02_exact_replay_of_historical_a1_coefficients(self):
        path=ROOT/'tests/aes_comparison/results/grid5x5_aes/cases/A1_seed_0/trace.jsonl'
        if not path.exists():self.skipTest('Historical trace unavailable')
        scheduler=AdaptiveEntropy(DEFAULT_CONFIG);count=0
        for line in path.read_text().splitlines():
            row=json.loads(line);scheduler.begin_batch(torch.tensor([[row['td_q90']]]))
            for coefficient in row['entropy_coefficients']:
                self.assertEqual(scheduler.coefficient(torch.tensor(1.)),coefficient);count+=1
        self.assertEqual(count,1200)

    def test_03_td_uses_mean_before_absolute_quantile(self):
        r=torch.tensor([[-1.,-2.],[-3.,-4.],[-5.,-6.]])
        center=torch.tensor([[2.,4.],[3.,5.],[4.,6.]])
        q=center.unsqueeze(-1)+torch.tensor([-10.,0.,10.])
        expected=r[:-1]+.95*center[1:]-center[:-1]
        equal(rollout_td(r,q,.95),expected)
        equal(rollout_td(r,center.unsqueeze(-1),.95),expected)
        self.assertFalse(rollout_td(r,q,.95).requires_grad)

    def test_04_disabled_all_modes_exact_cpu_and_gpu(self):
        old=before_module('driver_unicorn.py','before_aes_driver');records=[]
        with patch.object(AES_PARAMS,'ENABLED',False):
            for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
                for variant in ('unicorn','disppo'):
                    for clipping in ('fixed_clipping','kl2clip','dppo_full_tv'):
                        with patch.object(NETWORK_PARAMS,'CLIPPING',clipping):
                            torch.manual_seed(19);network=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
                            data=batch(network,clipping);reference=copy.deepcopy(network).to(device);network.to(device)
                            rng=capture_rng();expected=old.calculate_gradients_ma_ppo(reference,device,data);after_rng=capture_rng()
                            restore_rng(rng);actual=driver.calculate_gradients_ma_ppo(network,device,data)
                            equal(expected,actual);equal(after_rng,capture_rng());equal(reference.state_dict(),network.state_dict())
                            equal(reference.actor_optimizer.state_dict(),network.actor_optimizer.state_dict())
                            equal(reference.critic_optimizer.state_dict(),network.critic_optimizer.state_dict())
                            records.append({'device':device,'variant':variant,'clipping':clipping,'losses_weights_adam_rng_exact':True})
        (OUT/'disabled_parity.json').write_text(json.dumps(records,indent=2)+'\n')

    def test_05_enabled_all_modes_and_critic_unchanged(self):
        records=[]
        for variant in ('unicorn','disppo'):
            for clipping in ('fixed_clipping','kl2clip','dppo_full_tv'):
                torch.manual_seed(29);network=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
                with patch.object(NETWORK_PARAMS,'CLIPPING',clipping):
                    data=batch(network,clipping);reference=copy.deepcopy(network);rng=capture_rng()
                    with patch.object(AES_PARAMS,'ENABLED',False):driver.calculate_gradients_ma_ppo(reference,'cpu',data)
                    expected_rng=capture_rng();restore_rng(rng)
                    scheduler=AdaptiveEntropy(DEFAULT_CONFIG);scheduler.begin_batch(torch.ones(data[0].shape[:2])*4)
                    with patch.object(AES_PARAMS,'ENABLED',True):
                        result=driver.calculate_gradients_ma_ppo(network,'cpu',data,entropy_scheduler=scheduler)
                        with self.assertRaises(ValueError):driver.calculate_gradients_ma_ppo(network,'cpu',data)
                    equal(expected_rng,capture_rng());equal(reference.critic_network.state_dict(),network.critic_network.state_dict())
                    equal(reference.critic_optimizer.state_dict(),network.critic_optimizer.state_dict())
                    self.assertTrue(np.isfinite(result).all());self.assertEqual(scheduler.step,6)
                    self.assertTrue(any(not torch.equal(a,b) for a,b in zip(reference.actor_network.parameters(),network.actor_network.parameters())))
                    records.append({'variant':variant,'clipping':clipping,'finite_six_epoch_update':True,'critic_and_rng_exact':True})
        (OUT/'enabled_combinations.json').write_text(json.dumps(records,indent=2)+'\n')

    def test_06_runner_buffers_rng_and_single_forward(self):
        from runner_unicorn import Runner
        Base=Runner.__ray_metadata__.modified_class.__ray_actor_class__
        old=before_module('runner_unicorn.py','before_aes_runner').Runner.__ray_metadata__.modified_class.__ray_actor_class__
        for variant in ('unicorn','disppo'):
            for clipping in ('fixed_clipping','kl2clip','dppo_full_tv'):
                with patch.object(NETWORK_PARAMS,'CLIPPING',clipping):
                    runner=Base.__new__(Base);runner.local_network=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
                    runner.env=types.SimpleNamespace(tls_list=['a','b']);runner.device='cpu'
                    t,n=5,2;obs=torch.randn(t,n,12,8);phase=torch.randint(0,2,(t,n,5,12)).float()
                    runner.experience_buffers=[list(obs),list(torch.zeros(t,n,dtype=torch.long)),list(-np.random.rand(t,n)),
                        list(torch.zeros(t,n)),list(torch.zeros(t,n,5)),list(phase),list(torch.randn(t,n,5,55)),list(torch.randn(t,n,12))]
                    runner.sampled_policies=[torch.ones(1,n,5)/5 for _ in range(t)] if clipping=='dppo_full_tv' else None
                    runner.return_buffers=[None]*10;rng=capture_rng();old.calculate_advantage_values(runner)
                    expected=copy.deepcopy(runner.return_buffers);end_rng=capture_rng()
                    for enabled in (False,True):
                        restore_rng(rng);runner.return_buffers=[None]*10;calls=[];forward=runner.local_network.forward_v
                        def capture(*a,**kw):
                            result=forward(*a,**kw);calls.append(result[0]);return result
                        with patch.object(AES_PARAMS,'ENABLED',enabled),patch.object(runner.local_network,'forward_v',capture):
                            Base.calculate_advantage_values(runner)
                        equal(expected,runner.return_buffers);equal(end_rng,capture_rng());self.assertEqual(len(calls),1)
                        if enabled:
                            equal(runner.aes_td,rollout_td(runner.experience_buffers[2],calls[0],NETWORK_PARAMS.GAMMA))

    def test_07_config_and_current_selection_contract(self):
        old=before_module('training.py','before_aes_training')
        with patch.object(AES_PARAMS,'ENABLED',False):
            self.assertNotEqual(old.training_contract('Unicorn'),training.training_contract('Unicorn'))
            self.assertEqual(training.training_contract('Unicorn')['selection_rule'],
                             'trex_inspired_validation_att_v1')
        with patch.object(AES_PARAMS,'ENABLED',True):
            self.assertIn('aes',training.training_contract('Unicorn'))
            with self.assertRaisesRegex(ValueError,'Unicorn driver only'):
                training.train('HeteroLight',None,None,None,None,None)
        for change in ({'q':2},{'ema_decay':1},{'kappa':0},{'minimum':.1},{'q':True},{'maximum':float('inf')}):
            with self.assertRaises(ValueError):validate_config({**DEFAULT_CONFIG,**change})
        code=(ROOT/'parameters.py').read_text();base=yaml.safe_load((ROOT/'config.yaml').read_text())
        previous=os.environ.get('UNICORN_SETTINGS_JSON')
        try:
            for value in ('true',1,0,None,{}):
                os.environ['UNICORN_SETTINGS_JSON']=json.dumps({**base,'aes':value})
                with self.assertRaisesRegex(ValueError,'YAML boolean'):exec(compile(code,'parameters.py','exec'),{'__file__':str(ROOT/'parameters.py')})
            old_cfg={k:v for k,v in base.items() if k not in ('aes','aes_config')}
            os.environ['UNICORN_SETTINGS_JSON']=json.dumps(old_cfg);scope={'__file__':str(ROOT/'parameters.py')}
            exec(compile(code,'parameters.py','exec'),scope);self.assertFalse(scope['AES_PARAMS'].ENABLED)
        finally:
            if previous is None:os.environ.pop('UNICORN_SETTINGS_JSON',None)
            else:os.environ['UNICORN_SETTINGS_JSON']=previous

    def test_08_weight_loading_independent_of_aes_flag(self):
        env=types.SimpleNamespace(tls_obs_space=[12,8],tls_int_attr_space=55,tls_max_phase_dim=5,tls_agent_space=2,net_file_name='grid_network_5_5')
        old=before_module('model_io.py','before_aes_modelio')
        for variant in ('unicorn','disppo'):
            model=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
            with patch.object(AES_PARAMS,'ENABLED',False):
                equal(weights_snapshot(model,env,'Unicorn',1),old.weights_snapshot(model,env,'Unicorn',1))
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'weights.pkl'
                with patch.object(AES_PARAMS,'ENABLED',True):atomic_save(weights_snapshot(model,env,'Unicorn',1),path)
                with patch.object(AES_PARAMS,'ENABLED',False):
                    loaded=evaluation_model(env,'Unicorn',path);load_weights(path,loaded,env,'Unicorn','cpu')
                equal(model.state_dict(),loaded.state_dict())

    def test_09_saturation_validation_and_recovery_log(self):
        for value,want in [(0.,DEFAULT_CONFIG['minimum']),(1e10,DEFAULT_CONFIG['maximum'])]:
            s=AdaptiveEntropy(DEFAULT_CONFIG);s.begin_batch(torch.full((2,3),value))
            self.assertEqual(s.coefficient(torch.tensor(1.)),want)
        s=AdaptiveEntropy(DEFAULT_CONFIG)
        for td in (torch.tensor([]),torch.tensor([[float('nan')]])):
            with self.assertRaises(ValueError):s.begin_batch(td)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'aes.jsonl';p.write_text('{"completed_updates":1}\n{"completed_updates":2}\n{"broken')
            training.prepare_aes_log(p,1)
            self.assertEqual(p.read_text(),'{"completed_updates": 1}\n')


if __name__=='__main__':unittest.main(verbosity=2)
