"""Production DisPPO regression checks; no training dependency on this file."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tests/production_disppo_scale_checks'
BASELINE_OUT = ROOT / 'tests/production_disppo_checks'
sys.path.insert(0, str(ROOT))
from disppo import distributional_gae, quantile_huber_loss, validate_config, OrderedQuantileOffsets
from utils import normalize_advantages
from models.Unicorn import Unicorn
from parameters import NETWORK_PARAMS, TRAIN_PARAMS
from model_io import capture_rng, restore_rng, weights_snapshot, atomic_save, load_weights, evaluation_model

torch.set_num_threads(1)


def old_module(file, name):
    if (BASELINE_OUT / 'before.tar').exists():
        with tarfile.open(BASELINE_OUT / 'before.tar') as archive:
            text = archive.extractfile(file).read().decode()
    else:
        commit=(BASELINE_OUT/'before_commit.txt').read_text().strip()
        text=subprocess.check_output(['git','show',f'{commit}:{file}'],cwd=ROOT,text=True)
    if file.startswith('driver_'):
        # Intentional requested behavior change: compare against the old driver
        # with ONLY the missing parentheses corrected, not the known wrong math.
        old='batch_advantages - batch_advantages.mean() / (batch_advantages.std() + 1e-5)'
        new='(batch_advantages - batch_advantages.mean()) / (batch_advantages.std() + 1e-5)'
        assert text.count(old)==1
        text=text.replace(old,new)
    module = types.ModuleType(name)
    exec(compile(text, file, 'exec'), module.__dict__)
    return module


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), 'Tensor differs'
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal(x, y)
    else:
        assert a == b, (a, b)


def batch(model, clipping='fixed_clipping'):
    t, n, p = 5, model.agent_dim * TRAIN_PARAMS.NUM_META_AGENTS, 5
    obs = torch.randn(t, n, 12, 8)
    phase = torch.randint(0, 2, (t, n, p, 12)).float()
    attr = torch.randn(t, n, p, 55)
    mask = torch.zeros(t, n, p)
    mask[:, ::2, 3:] = 1
    neighbor = torch.randn(t, n, 12)
    with torch.no_grad():
        policy = model(obs, phase, attr, mask, None, TRAIN_PARAMS.NUM_META_AGENTS)[0]
        dist = torch.distributions.Categorical(policy)
        actions = dist.sample()
        old_log = dist.log_prob(actions)
    advantages = torch.randn(t, n)
    targets = torch.randn(t, n) - 20
    data = [obs, actions, old_log, mask, phase, attr, torch.randn_like(obs), neighbor, advantages, targets]
    if model.ppo_variant == 'disppo':
        with torch.no_grad(): q = model.forward_v(obs, phase, attr, mask, None, neighbor, TRAIN_PARAMS.NUM_META_AGENTS)[0]
        data[8], data[9] = distributional_gae(-torch.rand(t,n), q, torch.zeros_like(q[-1]), .95, .95)
        data.append(q)
    if clipping == 'dppo_full_tv': data.append(policy)
    return data


class DisPPOChecks(unittest.TestCase):
    def test_01_baseline_initialization_and_update_exact(self):
        import driver_unicorn
        reference = old_module('models/Unicorn.py', 'before_unicorn')
        before_driver = old_module('driver_unicorn.py', 'before_driver')
        records=[]
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(31)
            before = reference.Unicorn([12,8], 2, 55, 1e-4, 2e-4)
            torch.manual_seed(31)
            after = Unicorn([12,8], 2, 55, 1e-4, 2e-4, ppo_variant='unicorn')
            equal(before.state_dict(), after.state_dict())
            data = batch(after)
            before.to(device);after.to(device)
            rng = capture_rng()
            expected = before_driver.calculate_gradients_ma_ppo(before, device, data)
            restore_rng(rng)
            actual = driver_unicorn.calculate_gradients_ma_ppo(after, device, data)
            equal(expected, actual)
            equal(before.state_dict(), after.state_dict())
            equal(before.actor_optimizer.state_dict(), after.actor_optimizer.state_dict())
            equal(before.critic_optimizer.state_dict(), after.critic_optimizer.state_dict())
            records.append({'device':device,'initial_weights_exact':True,'six_epoch_losses_exact':True,
                'updated_weights_max_difference':0,'both_adam_states_exact':True})
        (OUT/'baseline_parity.json').write_text(json.dumps({'reference':'original code with only advantage parentheses fixed',
            'devices':records},indent=2))

    def test_02_author_dgae_and_quantile_loss(self):
        # Extract pure reference functions only; no import of the author's LLM stack.
        author = ROOT.parent/'参考代码/Disppo-main/verl/trainer/ppo/core_algos.py'
        import math
        def mean(x,m): return (x*m).sum()/m.sum()
        def whiten(x,m): return (x-mean(x,m))*torch.rsqrt(((x-mean(x,m)).square()*m).sum()/(m.sum()-1)+1e-8)
        vf=types.SimpleNamespace(masked_mean=mean,masked_whiten=whiten,
            clip_by_value=lambda x,lo,hi:torch.maximum(torch.minimum(x,hi),lo),
            huber_loss=lambda x,k:torch.where(x.abs()<=k,.5*x*x,k*(x.abs()-.5*k)))
        nodes=[]
        for node in ast.parse(author.read_text()).body:
            if isinstance(node,ast.FunctionDef) and node.name in ('compute_distributional_gae_advantage_return','compute_quantile_value_loss'):
                node.decorator_list=[];nodes.append(node)
        ns={'torch':torch,'math':math,'verl_F':vf,'agg_loss':lambda x,m,mode:mean(x,m)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(author),'exec'),ns)
        torch.manual_seed(91)
        q=torch.sort(torch.randn(9,3,17),dim=-1).values
        rewards=-torch.rand(9,3)
        adv,target=distributional_gae(rewards,q,torch.zeros_like(q[-1]),.95,.95)
        ref_adv,ref_target,*_=ns['compute_distributional_gae_advantage_return'](rewards.T,q.permute(1,0,2),torch.ones_like(rewards.T),.95,.95)
        torch.testing.assert_close(target.permute(1,0,2),ref_target,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(whiten(adv,torch.ones_like(adv)).T,ref_adv,atol=2e-6,rtol=2e-6)
        for clip in (None,.2):
            prediction=(q+.3*torch.randn_like(q)).requires_grad_()
            ref_prediction=prediction.detach().clone().requires_grad_()
            actual=quantile_huber_loss(prediction,target,q,value_clip=clip)
            expected=ns['compute_quantile_value_loss'](ref_prediction,q,target,torch.ones(9,3),float('inf') if clip is None else clip)[0]
            torch.testing.assert_close(actual,expected)
            actual.backward();expected.backward()
            torch.testing.assert_close(prediction.grad,ref_prediction.grad)
        terminated=torch.ones_like(rewards,dtype=torch.bool)
        _,terminal_target=distributional_gae(rewards,q,torch.full_like(q[-1],100),.95,.95,terminated)
        torch.testing.assert_close(terminal_target,rewards.unsqueeze(-1).expand_as(q))
        (OUT/'author_parity.json').write_text(json.dumps({'dgae_targets_and_raw_advantages':True,'quantile_loss_and_gradients':True,
            'normalization':'shared centered standard deviation formula, tested separately',
            'value_clipping':True,'true_terminal_and_bootstrap':True,'author_sha256':hashlib.sha256(author.read_bytes()).hexdigest()},indent=2))

    def test_03_variants_and_all_clipping_modes(self):
        import driver_unicorn
        original=NETWORK_PARAMS.CLIPPING
        rows=[]
        try:
            for variant in ('unicorn','disppo'):
                for clipping in ('fixed_clipping','kl2clip','dppo_full_tv'):
                    NETWORK_PARAMS.CLIPPING=clipping
                    torch.manual_seed(17)
                    model=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
                    data=batch(model,clipping)
                    losses=driver_unicorn.calculate_gradients_ma_ppo(model,'cpu',data)
                    self.assertTrue(np.isfinite(losses).all())
                    if variant=='disppo':
                        q=model.forward_v(data[0],data[4],data[5],data[3],None,data[7],TRAIN_PARAMS.NUM_META_AGENTS)[0]
                        self.assertEqual(q.shape[-1],17)
                        self.assertTrue((q[...,1:]>=q[...,:-1]).all())
                        self.assertTrue(model.critic_network.quantile_head.delta.weight.grad.abs().sum()>0)
                    rows.append({'ppo_variant':variant,'clipping':clipping,'finite_losses':True,'epochs':NETWORK_PARAMS.K_EPOCH})
        finally: NETWORK_PARAMS.CLIPPING=original
        (OUT/'combinations.json').write_text(json.dumps(rows,indent=2))

    def test_04_configurable_head_and_checkpoint_architecture(self):
        env=types.SimpleNamespace(tls_obs_space=[12,8],tls_int_attr_space=55,tls_max_phase_dim=5,
                                   tls_agent_space=2,net_file_name='grid_network_5_5')
        config=dict(NETWORK_PARAMS.DISPPO,num_quantiles=9,gae_lambda=.8,huber_kappa=.5,value_clip=.2)
        model=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo',disppo_config=config)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.pkl'
            saved=weights_snapshot(model,env,'Unicorn',1)
            self.assertEqual(saved['ppo']['value_head'],'phase_sum_zero_mean_offsets')
            atomic_save(saved,path)
            # Current YAML is unicorn/17; architecture must still be disppo/9.
            restored=evaluation_model(env,'Unicorn',path)
            self.assertEqual(restored.disppo_config,config)
            load_weights(path,restored,env,'Unicorn','cpu')
            equal(model.state_dict(),restored.state_dict())
            wrong=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn')
            with self.assertRaisesRegex(ValueError,'PPO module'):load_weights(path,wrong,env,'Unicorn','cpu')
            # Agent count does not alter shared weights.
            env.tls_agent_space=4
            larger=evaluation_model(env,'Unicorn',path)
            load_weights(path,larger,env,'Unicorn','cpu')
            # No conversion/fallback to the removed pooled-center architecture.
            saved['ppo'].pop('value_head')
            atomic_save(saved,path)
            with self.assertRaisesRegex(ValueError,'PPO module'):load_weights(path,restored,env,'Unicorn','cpu')
        for key,value in [('num_quantiles',2),('gae_lambda',1.1),('huber_kappa',0),('value_clip',True)]:
            with self.assertRaises(ValueError):validate_config(dict(config,**{key:value}))
        (OUT/'checkpoint_architecture.json').write_text(json.dumps({'saved_variant_overrides_training_config':True,
            'saved_quantiles_9':True,'mismatched_module_rejected':True,'different_agent_count_supported':True},indent=2))

    def test_05_yaml_dispatch_and_invalid_values(self):
        defaults=yaml.safe_load((ROOT/'config.yaml').read_text())
        for variant,count,success in [('unicorn',17,True),('disppo',9,True),('typo',17,False),('disppo',2,False)]:
            config=copy.deepcopy(defaults);config['ppo_variant']=variant;config['disppo']['num_quantiles']=count
            process=subprocess.run([sys.executable,'-B','-c',
                'from models.Unicorn import Unicorn; m=Unicorn([12,8],2,55,1e-4,2e-4); print(m.ppo_variant)'],
                cwd=ROOT,env={**os.environ,'UNICORN_SETTINGS_JSON':json.dumps(config)},capture_output=True,text=True,timeout=20)
            self.assertEqual(process.returncode==0,success,process.stderr)
            if success:self.assertEqual(process.stdout.strip(),variant)

    def test_06_quantile_head_does_not_shift_initial_actor_sampling(self):
        torch.manual_seed(101)
        baseline=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn')
        baseline_rng=torch.get_rng_state()
        torch.manual_seed(101)
        distributional=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo')
        self.assertTrue(torch.equal(baseline_rng,torch.get_rng_state()))
        equal(baseline.actor_network.state_dict(),distributional.actor_network.state_dict())
        data=batch(baseline)
        rng=capture_rng()
        a=baseline(*[data[i] for i in (0,4,5,3)],None,TRAIN_PARAMS.NUM_META_AGENTS)[0]
        restore_rng(rng)
        b=distributional(*[data[i] for i in (0,4,5,3)],None,TRAIN_PARAMS.NUM_META_AGENTS)[0]
        self.assertTrue(torch.equal(a,b))
        (OUT/'initial_actor_sampling.json').write_text(json.dumps({'actor_weights_exact':True,
            'post_initialization_rng_exact':True,'initial_policy_probabilities_exact':True},indent=2))

    def test_07_shared_normalization_math_and_driver_inputs(self):
        import driver_unicorn
        from unittest.mock import patch
        x=torch.tensor([[-11.,-3.,2.],[4.,5.,19.]])
        expected=(x-x.mean())/(x.std()+1e-5)
        self.assertTrue(torch.equal(normalize_advantages(x),expected))
        self.assertLess(abs(float(normalize_advantages(x).mean())),1e-7)
        self.assertTrue(torch.equal(normalize_advantages(torch.ones(1)),torch.zeros(1)))
        actual=[]
        for variant in ('unicorn','disppo'):
            model=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant=variant)
            data=batch(model);data[8]=x.repeat(5,2).reshape_as(data[8])
            observed=[]
            def capture(a):
                y=normalize_advantages(a);observed.append(y.detach().clone());return y
            with patch.object(driver_unicorn,'normalize_advantages',capture):
                driver_unicorn.calculate_gradients_ma_ppo(model,'cpu',data)
            self.assertEqual(len(observed),1)
            actual.append(observed[0])
        self.assertTrue(torch.equal(*actual))
        (OUT/'normalization.json').write_text(json.dumps({'centered_formula':True,'unbiased_std':True,
            'unicorn_and_disppo_identical_preprocessing':True,'singleton_no_nan':True},indent=2))

    def test_08_phase_sum_mean_and_zero_mean_offsets(self):
        from torch import nn
        records=[]
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(19)
            scalar=Unicorn([12,8],3,55,1e-4,2e-4,ppo_variant='unicorn').to(device)
            torch.manual_seed(19)
            model=Unicorn([12,8],3,55,1e-4,2e-4,ppo_variant='disppo').to(device)
            args=(torch.randn(4,3,12,8,device=device),torch.randn(4,3,5,12,device=device),
                  torch.randn(4,3,5,55,device=device),torch.zeros(4,3,5,device=device),None,
                  torch.randn(4,3,12,device=device))
            args[3][:,0,1:]=1;args[3][:,1,3:]=1
            rng=capture_rng();base=scalar.forward_v(*args)[0]
            restore_rng(rng);q=model.forward_v(*args)[0]
            torch.testing.assert_close(q.mean(-1,keepdim=True),base,atol=1e-6,rtol=1e-6)
            # Nonuniform learned gaps must also preserve the original summed
            # scalar, not just symmetric initialization. Test after an update.
            nn.init.normal_(model.critic_network.quantile_head.delta.weight,std=.1)
            captured=[]
            hook=model.critic_network.value_layer[-1].register_forward_hook(lambda m,a,o:captured.append(o))
            q=model.forward_v(*args)[0]
            baseline=captured[-1].reshape(*args[3].shape).masked_fill(args[3].bool(),0).sum(-1,keepdim=True)
            torch.testing.assert_close(q.mean(-1,keepdim=True),baseline,atol=2e-6,rtol=2e-6)
            self.assertTrue((q[...,1:]>=q[...,:-1]).all())
            (q.square().mean()).backward();model.critic_optimizer.step();model.critic_optimizer.zero_grad()
            q=model.forward_v(*args)[0]
            baseline=captured[-1].reshape(*args[3].shape).masked_fill(args[3].bool(),0).sum(-1,keepdim=True)
            error=float((q.mean(-1,keepdim=True)-baseline).abs().max())
            torch.testing.assert_close(q.mean(-1,keepdim=True),baseline,atol=2e-6,rtol=2e-6)
            hook.remove()
            head=model.critic_network.quantile_head
            features=torch.randn(2,512,device=device);offsets=head(features)
            torch.testing.assert_close(offsets.mean(-1),torch.zeros(2,device=device),atol=1e-6,rtol=0)
            self.assertTrue((offsets[...,1:]>=offsets[...,:-1]).all())
            records.append({'device':device,'legal_phase_counts':[1,3,5],
                'initial_scalar_scale_preserved':True,'after_update_mean_error':error,'ordered':True,'offset_mean_zero':True})
        (OUT/'value_scale.json').write_text(json.dumps(records,indent=2))

    def test_09_heterolight_only_changes_requested_normalization(self):
        import driver_heterolight
        from models.HeteroLight import HeteroLight
        reference=old_module('models/HeteroLight.py','before_heterolight')
        driver=old_module('driver_heterolight.py','before_heterolight_driver')
        torch.manual_seed(34)
        before=reference.HeteroLight([12,8],2,55,1e-4,2e-4)
        torch.manual_seed(34)
        after=HeteroLight([12,8],2,55,1e-4,2e-4)
        equal(before.state_dict(),after.state_dict())
        data=batch(Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn'))
        # HeteroLight omits the neighbor-action slot from the shared field order.
        data=data[:7]+data[8:10]
        rng=capture_rng();expected=driver.calculate_gradients_ma_ppo(before,'cpu',data)
        restore_rng(rng);actual=driver_heterolight.calculate_gradients_ma_ppo(after,'cpu',data)
        equal(expected,actual);equal(before.state_dict(),after.state_dict())
        equal(before.actor_optimizer.state_dict(),after.actor_optimizer.state_dict())
        equal(before.critic_optimizer.state_dict(),after.critic_optimizer.state_dict())
        (OUT/'heterolight_parity.json').write_text(json.dumps({'reference':'original code with only advantage parentheses fixed',
            'six_epoch_losses_weights_and_adam_exact':True},indent=2))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    unittest.main(verbosity=2)
