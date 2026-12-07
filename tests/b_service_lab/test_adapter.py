import importlib.util,sys
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent

def adapter():
    if not (HERE/'methods.py').exists():raise AssertionError('New bounded adapter missing')
    archive=HERE.parents[1]/'tests/traffic_suite/results/screen_v1/framework'
    sys.path.insert(0,str(archive))
    try:
        spec=importlib.util.spec_from_file_location('legacy_methods',archive/'methods.py')
        legacy=importlib.util.module_from_spec(spec);sys.modules['legacy_methods']=legacy;spec.loader.exec_module(legacy)
        spec=importlib.util.spec_from_file_location('new_service_method',HERE/'methods.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    finally:sys.path.remove(str(archive))

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.actor_network=nn.Module();self.actor_network.policy_layer=nn.Sequential(nn.Linear(8,4),nn.ReLU(),nn.Linear(4,1))
        self.actor_optimizer=torch.optim.Adam(self.actor_network.parameters(),lr=1e-4)

class AdapterTests(unittest.TestCase):
    def cfg(self):return dict(method='b_service',context_dim=12,curriculum=dict(nominal_fraction=.6,seed=0),
        service=dict(residual_bound=.5,initialization_seed=90131))
    def test_zero_start_preserves_native_logits_and_rng(self):
        m=adapter();model=Tiny();x=torch.randn(2,5,8);original=model.actor_network.policy_layer(x).detach();rng=torch.get_rng_state().clone()
        method=m.Method(self.cfg());method.attach(model)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        method.set_context(model,torch.randn(2,5,12));self.assertTrue(torch.equal(model.actor_network.policy_layer(x),original))
    def test_adapter_init_never_reseeds_cuda(self):
        from unittest.mock import patch
        m=adapter();model=Tiny();method=m.Method(self.cfg())
        with patch.object(torch.cuda,'manual_seed_all') as seed:
            method.attach(model)
        seed.assert_not_called()
    def test_context_alignment_bounds_gradients_and_optimizer_registration(self):
        m=adapter();model=Tiny();method=m.Method(self.cfg());method.attach(model);x=torch.randn(2,5,8)
        with self.assertRaisesRegex(ValueError,'context'):model.actor_network.policy_layer(x)
        method.set_context(model,torch.randn(2,4,12))
        with self.assertRaisesRegex(ValueError,'alignment'):model.actor_network.policy_layer(x)
        method.set_context(model,torch.randn(2,5,12));y=model.actor_network.policy_layer(x);y.sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.actor_network.service_readout.parameters() if p.grad is not None),0)
        optim={id(p) for group in model.actor_optimizer.param_groups for p in group['params']}
        self.assertTrue(all(id(p) in optim for p in model.actor_network.service_readout.parameters()))
        model.actor_network.service_readout[-1].weight.data.fill_(1e6)
        base=model.actor_network.policy_layer[:](x) # same attached stack, no hook on sliced new Sequential
        result=model.actor_network.policy_layer(x)
        self.assertLessEqual(float((result-base).abs().max()),.500001)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
