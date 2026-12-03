"""Actor architecture only; keep native PPO, VAE, ISR and Critic objectives."""
import json
import os
from pathlib import Path
import torch
from engine_method import BaseMethod
from movement import attach_actor
from diagnostics import mean_scalars

METADATA=None


class MpaMethod(BaseMethod):
    name='unicorn'
    mode=None
    config_overrides={}
    def attach(self,model):
        if not hasattr(self,'steps'):self.steps=0
        if self.name=='unicorn':return
        if METADATA is None:raise RuntimeError('Construct an environment before its MPA model')
        valid,counts=METADATA
        if valid.shape!=(model.agent_dim,model.input_dim[0]):raise ValueError('Environment/model movement metadata mismatch')
        cfg=json.loads((Path(os.environ['UNICORN_LAB_STUDY'])/'protocol.json').read_text())['mpa']
        cfg.update(self.config_overrides)
        attach_actor(model,self.mode or self.name,valid,counts,cfg)
    def prepare(self,model,extra,window):
        super().prepare(model,extra,window)
        self.epoch_records=[];self.parameter_before={}
        if self.name=='unicorn':return
        model.actor_network.mpa.diagnose=True
        groups=dict(mpa=model.actor_network.mpa,actor_policy=model.actor_network.policy_layer)
        for name,module in groups.items():
            self.parameter_before[name]=[(p,p.detach().clone()) for p in module.parameters()]
    def actor_loss(self,model,policy,ratio):
        if self.name!='unicorn':
            self.stats.update(model.actor_network.mpa.stats)
            self.epoch_records.append(dict(model.actor_network.mpa.stats))
        return None
    def after_update(self,model):
        self.steps+=1
        if self.name=='unicorn':return
        head=model.actor_network.mpa
        self.stats.update(mean_scalars(self.epoch_records))
        self.stats['probe_actor_epochs']=len(self.epoch_records)
        for label,module in [('query',head.query),('key',head.key),('value',head.value),('mix',head.mix),('encoder',head.encoder),('output',head.output)]:
            values=[p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
            self.stats['mpa_gradient_'+label]=float(torch.stack(values).sum().sqrt()) if values else 0.
        if head.mode=='mpa':self.stats['mpa_gradient_relation_bias']=float(head.relation_bias.grad.norm()) if head.relation_bias.grad is not None else 0.
        with torch.no_grad():
            for name,pairs in self.parameter_before.items():
                change=torch.stack([(p-old).square().sum() for p,old in pairs]).sum().sqrt()
                size=torch.stack([old.square().sum() for p,old in pairs]).sum().sqrt()
                self.stats[name+'_parameter_update_norm']=float(change)
                self.stats[name+'_parameter_relative_update']=float(change/size) if float(size)>1e-12 else None
            self.stats['mpa_output_weight_norm']=float(head.output.weight.norm())
        self.parameter_before={};head.diagnose=False
    def extra_state(self,model):return dict(mpa_steps=self.steps)
    def restore_extra(self,model,state):self.steps=state['mpa_steps']
