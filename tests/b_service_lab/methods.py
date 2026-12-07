"""Bounded, zero-start causal service readout; native PPO/critic retained."""
import copy
import torch
from torch import nn
from legacy_methods import Method as LegacyMethod

class Method(LegacyMethod):
    def __init__(self,cfg):
        base=copy.deepcopy(cfg);base.update(method='b',context_dim=0)
        super().__init__(base);self.cfg=cfg;self.name='b_service'
        self.SPEC=dict(name=self.name,mechanism='Causal phase service proxy with reliability, yellow loss, dynamic receiving and competition; bounded logit residual')
    def attach(self,model):
        actor=model.actor_network;actor._screen_context=None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.cfg['service']['initialization_seed'])
            actor.service_readout=nn.Sequential(nn.Linear(12,32),nn.ReLU(),nn.Linear(32,1))
            nn.init.zeros_(actor.service_readout[-1].weight);nn.init.zeros_(actor.service_readout[-1].bias)
        bound=float(self.cfg['service']['residual_bound'])
        def inject(module,args,logits):
            context=actor._screen_context
            if context is None:raise ValueError('Service context missing')
            x=args[0]
            if context.shape[-1]!=12 or context.numel()!=x.shape[0]*x.shape[1]*12:raise ValueError('Service context alignment mismatch')
            c=context.to(device=x.device,dtype=x.dtype).reshape(*x.shape[:-1],12)
            correction=bound*torch.tanh(actor.service_readout(c));actor._service_last=correction.detach()
            return logits+correction
        actor.policy_layer.register_forward_hook(inject)
        old=model.actor_optimizer;model.actor_optimizer=type(old)(actor.parameters(),**old.defaults)
    def path_stats(self,model):
        layer=model.actor_network.service_readout;last=getattr(model.actor_network,'_service_last',None)
        return dict(weight_norm=float(sum(p.detach().square().sum() for p in layer.parameters()).sqrt()),
            gradient_norm=float(sum(p.grad.square().sum() for p in layer.parameters() if p.grad is not None).sqrt()),
            correction_abs_mean=float(last.abs().mean()) if last is not None else 0.,
            correction_abs_max=float(last.abs().max()) if last is not None else 0.,
            near_bound_fraction=float((last.abs()>.49).float().mean()) if last is not None else 0.)
