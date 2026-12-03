"""New readout architecture; reuse original PPO, checkpoints and passive runtime."""
import json
import os
from pathlib import Path
import torch
from legacy_lab_method import MpaMethod as OriginalMethod
from diagnostics import mean_scalars
from movement import attach_actor

METADATA=None


class MpaMethod(OriginalMethod):
    def attach(self,model):
        if not hasattr(self,'steps'):self.steps=0
        if self.name=='unicorn':return
        if METADATA is None:raise RuntimeError('Environment metadata missing')
        valid,counts=METADATA
        cfg=json.loads((Path(os.environ['UNICORN_LAB_STUDY'])/'protocol.json').read_text())['mpa']
        cfg.update(self.config_overrides)
        attach_actor(model,self.mode or self.name,valid,counts,cfg)

    def after_update(self,model):
        self.steps+=1
        if self.name=='unicorn':return
        head=model.actor_network.mpa
        self.stats.update(mean_scalars(self.epoch_records));self.stats['probe_actor_epochs']=len(self.epoch_records)
        self.stats['mpa_parameters']=sum(p.numel() for p in head.parameters())
        for name,module in head.named_children():
            values=[p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
            if values:self.stats['mpa_gradient_'+name]=float(torch.stack(values).sum().sqrt())
        if hasattr(head,'relation_bias'):
            self.stats['mpa_gradient_relation_bias']=float(head.relation_bias.grad.norm()) if head.relation_bias.grad is not None else 0.
        with torch.no_grad():
            for name,pairs in self.parameter_before.items():
                change=torch.stack([(p-old).square().sum() for p,old in pairs]).sum().sqrt()
                size=torch.stack([old.square().sum() for p,old in pairs]).sum().sqrt()
                self.stats[name+'_parameter_update_norm']=float(change)
                self.stats[name+'_parameter_relative_update']=float(change/size) if float(size)>1e-12 else None
            self.stats['mpa_output_weight_norm']=float(head.output.weight.norm())
        self.parameter_before={};head.diagnose=False
