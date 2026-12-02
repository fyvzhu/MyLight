"""Test-only native Critic input residual; original PPO/QR/VAE objectives remain intact."""
import os
import copy
import numpy as np
import torch
from torch import nn


class Head(nn.Module):
    def __init__(self,output,method):
        super().__init__();self.method=method;self.context=None
        self.net=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Linear(32,output))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        if self.method=='r1':x=torch.cat([x[...,:8],torch.zeros_like(x[...,8:])],-1)
        return self.net(x)


class Inject:
    def __init__(self,head):self.head=head
    def __call__(self,module,args):
        if self.head.method=='r0':return args
        if self.head.context is None:raise RuntimeError('Receiving Critic called without aligned causal features')
        x=args[0];f=self.head.context
        if f.shape[-1]!=40 or f.numel()//40!=x.numel()//x.shape[-1]:
            raise ValueError('Receiving feature/time/Worker/phase alignment mismatch')
        delta=self.head(f.reshape(*x.shape[:-1],40).to(device=x.device,dtype=x.dtype))
        return (x+delta,*args[1:])


def attach(network):
    if network.ppo_variant!='disppo':return
    method=os.environ.get('UNICORN_RECEIVING_ARM','r0')
    if method not in ('r0','r1','r2'):raise ValueError('Invalid receiving method')
    critic=network.critic_network
    with torch.random.fork_rng(devices=[]):
        # Seed only a private CPU generator; torch.manual_seed also changes CUDA
        # streams and is inappropriate for a constructor-only initialization.
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(9019).get_state())
        critic.receiving=Head(critic.value_layer[0].in_features,method)
    critic.value_layer[0].register_forward_pre_hook(Inject(critic.receiving))
    network.critic_optimizer.add_param_group({'params':critic.receiving.parameters(),'lr':network.critic_lr})


def install_runner(remote):
    base=remote.__ray_metadata__.modified_class.__ray_actor_class__
    modified=remote.__ray_metadata__.modified_class
    original_run=base.run_episode_single_threaded;original_calc=base.calculate_advantage_values
    def episode(self):
        from receiving_features import Features
        trace=Features(self.env);self._receiving_rows=[]
        def before(module,args):
            phase=args[1].detach().cpu().numpy()
            if phase.ndim==4:phase=phase[0]
            self._receiving_rows.append(torch.from_numpy(trace.capture(phase)))
        hook=self.local_network.register_forward_pre_hook(before)
        step=self.env.step
        def run_step(action):
            result=step(action);trace.action_completed(action);return result
        self.env.step=run_step
        try:return original_run(self)
        finally:hook.remove();self.env.step=step;self.local_network.critic_network.receiving.context=None
    def calculate(self):
        f=torch.stack(self._receiving_rows)
        if len(f)!=len(self.experience_buffers[0]):raise ValueError('Rollout/feature length mismatch')
        self.local_network.critic_network.receiving.context=f.to(self.device)
        try:
            result=original_calc(self)
            if len(self.return_buffers)!=11:raise ValueError('Expected native fixed-clipping DisPPO buffers')
            self.return_buffers.append(f[:-1]);return result
        finally:self.local_network.critic_network.receiving.context=None
    for cls in (base,modified):
        cls.run_episode_single_threaded=episode;cls.calculate_advantage_values=calculate


def combine(native,jobs):
    buffers,metrics=native(jobs)  # native shuffles jobs IN PLACE; mirror this actual order.
    buffers.append(torch.cat([job[0][0][-1]for job in jobs],dim=1))
    return buffers,metrics


def update(native,network,device,buffers):
    head=network.critic_network.receiving
    if len(buffers)!=12:raise ValueError('Receiving PPO needs 11 native buffers plus features')
    head.context=buffers[-1].to(device)
    try:return native(network,device,buffers[:-1])
    finally:head.context=None


def initialize(network,parent):
    """Preserve every native Adam moment; only the new parameter group starts empty."""
    state=network.state_dict();saved=parent['model_state_dict']
    missing=set(state)-set(saved)
    if not missing or any(not k.startswith('critic_network.receiving.')for k in missing):
        raise ValueError('Unexpected parent/model architecture difference')
    if set(saved)-set(state):raise ValueError('Parent has unsupported weights')
    state.update(saved);network.load_state_dict(state)
    network.actor_optimizer.load_state_dict(copy.deepcopy(parent['training_state']['optimizers'][0]))
    old=copy.deepcopy(parent['training_state']['optimizers'][1])
    if len(old['param_groups'])!=1:raise ValueError('Expected original one-group Critic Adam')
    extra=network.critic_optimizer.state_dict()['param_groups'][1]
    network.critic_optimizer.load_state_dict({'state':old['state'],'param_groups':old['param_groups']+[extra]})
