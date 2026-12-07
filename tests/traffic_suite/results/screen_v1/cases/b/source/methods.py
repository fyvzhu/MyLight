"""Independent A–F adapters; native PPO remains the only policy update loop."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from curriculum import Curriculum


class Method:
    def __init__(self,cfg):
        self.cfg=cfg;self.name=cfg['method'];self.number=0;self.extra={};self.stats={}
        self.schedule=Curriculum(cfg['curriculum'])
        self.SPEC=dict(name=self.name,mechanism={
            'unicorn':'Native scalar Unicorn control',
            'a':'Learned phase×duration options on a 5-second clock, native PPO with wall-time discount',
            'b':'Actor receives measured upstream-entry event counts aligned by free-flow travel time',
            'c':'Actor receives detector-observed stopped residence and no-service memory',
            'd':'Scalar value target conditioning with bounded role-gradient aggregation',
            'e':'Training-only real SUMO counterfactual supervision with verified full-prefix replay',
            'f':'Bounded demand curriculum with >=60% nominal retention',
            'f_uniform':'Matched fixed demand pool with uniform nonnominal sampling'}[self.name])

    def attach(self,model):
        model.actor_network._screen_context=None
        if self.name=='a':
            from timing import install_critic
            install_critic(model.critic_network)
        k=self.cfg['context_dim']
        if k:
            actor=model.actor_network;old=actor.policy_layer[0]
            with torch.random.fork_rng(devices=[]):
                new=nn.Linear(old.in_features+k,old.out_features)
                with torch.no_grad():
                    new.weight[:,:old.in_features].copy_(old.weight)
                    new.weight[:,old.in_features:].zero_();new.bias.copy_(old.bias)
            actor.policy_layer[0]=new
            def inject(module,args):
                context=actor._screen_context
                if context is None:raise ValueError('Actor causal context missing')
                x=args[0];context=context.to(device=x.device,dtype=x.dtype)
                if context.shape[-1]!=k or context.numel()!=x.shape[0]*x.shape[1]*k:
                    raise ValueError('Actor context time/Worker/candidate alignment mismatch')
                return (torch.cat([x,context.reshape(*x.shape[:-1],k)],-1),)
            actor.policy_layer.register_forward_pre_hook(inject)
            old_optimizer=model.actor_optimizer
            model.actor_optimizer=type(old_optimizer)(actor.parameters(),**old_optimizer.defaults)
        if self.name=='d':
            from critic_balance import Balancer
            model.critic_network.screen_balance=Balancer(self.cfg['balance'])

    def set_context(self,model,context):model.actor_network._screen_context=context
    def clear(self,model):model.actor_network._screen_context=None

    def prepare(self,model,extra,window=None):
        self.extra=extra;self.stats={};self.set_context(model,extra['actor_context'])

    def teacher_active(self,number):
        return self.name=='e' and self.cfg['imitation_weight']>0 and number<self.cfg['imitation_decay_updates']

    def actor_loss(self,model,policy,ratio):
        if self.name!='e':return None
        labels=self.extra['teacher_labels'].long();valid=labels>=0
        count=int(valid.sum());self.stats['teacher_label_count']=count
        if not count:return None
        if (labels[valid]>=policy.shape[-1]).any():raise ValueError('Teacher label outside legal phase space')
        coefficient=self.cfg['imitation_weight']*max(0.,1-self.number/self.cfg['imitation_decay_updates'])
        loss=-policy[valid].gather(-1,labels[valid].unsqueeze(-1)).clamp_min(1e-12).log().mean()
        self.stats.update(imitation_weight=coefficient,imitation_loss=float(loss.detach()),
                          teacher_action_agreement=float((policy.argmax(-1)[valid]==labels[valid]).float().mean()),
                          teacher_margin_mean=float(self.extra['teacher_margins'][valid].mean()))
        return coefficient*loss

    def value_loss(self,model,values,targets):
        with torch.no_grad():
            prediction=values.squeeze(-1);error=prediction-targets
            variance=targets.var(unbiased=False)
            self.stats['value_prediction']=dict(bias=float(error.mean()),mae=float(error.abs().mean()),
                rmse=float(error.square().mean().sqrt()),target_mean=float(targets.mean()),
                target_std=float(variance.sqrt()),explained_variance=float(1-error.var(unbiased=False)/variance) if variance>1e-12 else None,
                roles={str(int(g)):dict(count=int((self.extra['groups']==g).sum()),
                    bias=float(error[self.extra['groups']==g].mean()),
                    rmse=float(error[self.extra['groups']==g].square().mean().sqrt()))
                    for g in self.extra['groups'].unique()})
        if self.name!='d':return (values.squeeze(-1)-targets).square().mean()
        value=model.critic_network.screen_balance.loss(values,targets,self.extra['groups'].long(),
                                                       list(model.critic_network.parameters()))
        self.stats['critic_balance']=model.critic_network.screen_balance.stats
        return value

    def after_update(self,model,summaries):
        if self.name in ('f','f_uniform'):
            for row in summaries:
                total=max(row['departed']+row['pending'],1)
                self.schedule.observe(row['context_id'],-row['all_unfinished_vehicle_seconds']/total/3600.)
            self.stats['context_probabilities']=self.schedule.probabilities(self.name=='f_uniform').tolist()
            self.write_schedule()

    def write_schedule(self):
        import os
        case=os.environ.get('UNICORN_LAB_CASE')
        if case:
            from lab_common import write
            write(Path(case)/'curriculum_schedule.json',dict(completed_updates=self.number,state=self.schedule.state_dict()))

    def extra_state(self,model):return dict(schedule=self.schedule.state_dict(),completed_updates=self.number)
    def restore_extra(self,model,state):
        self.schedule.load_state_dict(state['schedule']);self.number=int(state['completed_updates']);self.write_schedule()

    def choose_context(self,env,update,case):
        if self.name not in ('f','f_uniform') or env.test:return 0
        path=case/'curriculum_schedule.json'
        if path.exists():self.schedule.load_state_dict(json.loads(path.read_text())['state'])
        return self.schedule.choose(env.server_number,update,False,self.name=='f_uniform')
