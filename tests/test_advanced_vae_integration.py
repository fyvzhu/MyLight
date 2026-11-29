"""Regression checks for the production module; not imported by production."""
import ast
import copy
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import parameters as S
import driver_unicorn as driver
from models.Unicorn import Unicorn
from model_io import capture_rng,restore_rng
from advanced_vae import AdvancedVAE,DEFAULT_CONFIG,validate_config
torch.set_num_threads(1)
BASE=ROOT/'tests/advanced_vae_checks/baseline_source'


def equal(a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def original_update():
    tree=ast.parse((BASE/'driver_unicorn.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='calculate_gradients_ma_ppo')
    scope=dict(driver.__dict__)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(BASE/'driver_unicorn.py'),'exec'),scope)
    return scope['calculate_gradients_ma_ppo']


def data(net,device,clip,meta=2):
    t,n,p=4,net.agent_dim*meta,5
    obs=torch.randn(t,n,12,8,device=device)
    mask=torch.zeros(t,n,p,device=device);mask[:,::2,3:]=1
    phase=torch.randint(0,2,(1,n,p,12),device=device).float().expand(t,-1,-1,-1)
    attr=torch.randn(1,n,p,55,device=device).expand(t,-1,-1,-1)
    neighbor=torch.randn(t,n,12,device=device)
    with torch.no_grad():
        policy=net(obs,phase,attr,mask,None,meta)[0];dist=torch.distributions.Categorical(policy)
        action=dist.sample();logp=dist.log_prob(action)
    target=torch.cat((obs[1:],obs[-1:]),0)
    b=[obs,action,logp,mask,phase,attr,target,neighbor,torch.randn(t,n,device=device),torch.randn(t,n,device=device)]
    if net.ppo_variant=='disppo':
        from disppo import distributional_gae
        with torch.no_grad():q=net.forward_v(obs,phase,attr,mask,None,neighbor,meta)[0]
        b[8],b[9]=distributional_gae(-torch.rand(t,n,device=device),q,q[-1],.99,.95)
        b.append(q)
    if clip=='dppo_full_tv':b.append(policy)
    return b


class Checks(unittest.TestCase):
    def contexts(self,enabled,clip='fixed_clipping',joint=False):
        c=ExitStack();c.enter_context(patch.object(S.AES_PARAMS,'ENABLED',False))
        c.enter_context(patch.object(S.ADVANCED_VAE_PARAMS,'ENABLED',enabled))
        c.enter_context(patch.object(S.TRAIN_PARAMS,'NUM_META_AGENTS',2))
        c.enter_context(patch.object(S.NETWORK_PARAMS,'CLIPPING',clip))
        c.enter_context(patch.object(S.NETWORK_PARAMS,'CO_TRAIN',joint))
        return c

    def test_01_false_matches_before_cpu_cuda_and_old_model(self):
        if not BASE.exists():self.skipTest('Pre-change audit snapshot removed after verification')
        spec=importlib.util.spec_from_file_location('pre_advanced_model',BASE/'models/Unicorn.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            with self.contexts(False):
                torch.manual_seed(23);a=old.Unicorn([12,8],3,55,1e-4,1e-4,ppo_variant='unicorn').to(device)
                torch.manual_seed(23);b=Unicorn([12,8],3,55,1e-4,1e-4,ppo_variant='unicorn').to(device)
                equal(a.state_dict(),b.state_dict());batch=data(a,device,'fixed_clipping')
                for _ in range(2):
                    rng=capture_rng();x=original_update()(a,device,batch);after=capture_rng()
                    restore_rng(rng);y=driver.calculate_gradients_ma_ppo(b,device,batch)
                    equal(x,y);equal(after,capture_rng());equal(a.state_dict(),b.state_dict())
                    equal(a.actor_optimizer.state_dict(),b.actor_optimizer.state_dict())
                    equal(a.critic_optimizer.state_dict(),b.critic_optimizer.state_dict())


    def test_03_all_clipping_disppo_and_joint_shapes(self):
        for variant in ['unicorn','disppo']:
            for clip in ['fixed_clipping','kl2clip','dppo_full_tv']:
                for joint in [False,True]:
                    with self.subTest(variant=variant,clip=clip,joint=joint),self.contexts(True,clip,joint),patch.object(S.NETWORK_PARAMS,'K_EPOCH',2):
                        net=Unicorn([12,8],6 if joint else 3,55,1e-4,1e-4,ppo_variant=variant)
                        batch=data(net,'cpu',clip,1 if joint else 2)
                        adv=AdvancedVAE(net,DEFAULT_CONFIG)
                        losses=driver.calculate_gradients_ma_ppo(net,'cpu',batch,advanced_vae=adv)
                        self.assertTrue(np.isfinite(losses).all());self.assertEqual(adv.completed_updates,1)
                        self.assertGreater(adv.diagnostics()['actor/weighted_backbone_probe_gradient_norm'],0)
                        self.assertEqual(adv.diagnostics()['critic/target_requires_grad'],0)
                        self.assertTrue(all(p.grad is None for obj in adv.sides.values() for p in obj.target_encoder.parameters()))

    def test_04_resume_state_and_guards(self):
        with self.contexts(True):
            a=Unicorn([12,8],3,55,1e-4,1e-4,ppo_variant='unicorn');batch=data(a,'cpu','fixed_clipping')
            with self.assertRaises(ValueError):driver.calculate_gradients_ma_ppo(a,'cpu',batch)
            adv=AdvancedVAE(a,DEFAULT_CONFIG)
            driver.calculate_gradients_ma_ppo(a,'cpu',batch,advanced_vae=adv)
            state=copy.deepcopy(adv.state_dict());self.assertEqual(state['actor_steps'],6)
            b=Unicorn([12,8],3,55,1e-4,1e-4,ppo_variant='unicorn');b.load_state_dict(a.state_dict())
            other=AdvancedVAE(b,DEFAULT_CONFIG);other.load_state_dict(state,6)
            b.actor_optimizer.load_state_dict(a.actor_optimizer.state_dict());b.critic_optimizer.load_state_dict(a.critic_optimizer.state_dict())
            equal(adv.state_dict(),other.state_dict())
            with self.assertRaises(ValueError):other.load_state_dict(None,6)
            state['actor_steps']+=1
            with self.assertRaises(ValueError):other.load_state_dict(state,6)

    def test_05_config_and_no_tests_import(self):
        for key,value in [('free_nats',-1),('ema_decay',1),('actor_kl_beta',0),('latent_dim',True),('td_discount',float('nan'))]:
            with self.subTest(key=key):
                bad=dict(DEFAULT_CONFIG);bad[key]=value
                with self.assertRaises(ValueError):validate_config(bad)
        for name in ['advanced_vae.py','training.py','driver_unicorn.py','models/Unicorn.py']:
            tree=ast.parse((ROOT/name).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):self.assertFalse((node.module or '').startswith('tests'))


if __name__=='__main__':unittest.main(verbosity=2)
