"""Frozen native Unicorn modules, with explicit reproducible latent sampling.

No source patch: fork_rng replays native randn_like without changing its law.
The latent seed is an auxiliary random variable in the PPO behavior record.
"""
import copy
import importlib.util
import os
from pathlib import Path

import torch
from torch import nn


def get(config, key, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return type(value)(cpu(v) for v in value)
    return copy.deepcopy(value)


def frame_tensor(frame, device):
    if 'int_attr' not in frame:
        raise ValueError('Native online learners require actual int_attr geometry')
    f={k:torch.as_tensor(v,device=device) for k,v in frame.items()
       if hasattr(v,'shape') or isinstance(v,(tuple,list))}
    for k in ('obs','phase','int_attr','context','adj'):
        f[k]=f[k].float()
    f['valid']=f['valid'].bool(); f['move_valid']=f['move_valid'].bool()
    if not f['valid'].any(-1).all():
        raise ValueError('Each junction requires at least one legal action')
    return f


def neighbor_vector(f, actions):
    if 'neighbor_owner' in f:
        owner=f['neighbor_owner'].long()
        activation=f['neighbor_activation'].float()
        chosen=actions[owner.clamp_min(0)]
        value=activation.gather(-1,chosen.unsqueeze(-1)).squeeze(-1)
        return torch.where(owner==-1,torch.ones_like(value),
                           torch.where(owner>=0,value,torch.zeros_like(value)))
    # Synthetic/older adapters: only a documented topology approximation.
    phase=f['phase'][torch.arange(len(actions),device=actions.device),actions]
    adj=f['adj']; den=adj.sum(-1,keepdim=True)
    return torch.where(den>0,adj@phase/den.clamp_min(1),torch.ones_like(phase))*f['move_valid']


def _classes():
    root=Path(os.environ.get('MARL_NATIVE_ROOT',Path(__file__).resolve().parents[2]))
    path=root/'models'/'Unicorn.py'
    name='_llm_native_unicorn_'+str(abs(hash(str(path))))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    class _DeviceStableTorch:
        def __getattr__(self, name):
            return getattr(torch, name)
        def randn_like(self, reference, **kwargs):
            # CPU source law remains N(0,1); exactly replayable across CPU/CUDA.
            return torch.randn(reference.shape, dtype=torch.float32, device='cpu').to(
                device=reference.device, dtype=reference.dtype)
    module.torch = _DeviceStableTorch()
    return module.ActorNet,module.CriticNet


class NativePolicy(nn.Module):
    def __init__(self, spec, config, privileged=False):
        super().__init__()
        Actor,Critic=_classes()
        self.n=int(get(spec,'n_agents')); self.m=int(get(spec,'n_movements'))
        self.a=int(get(spec,'n_actions')); self.h=int(get(config,'native_hidden_dim',get(spec,'hidden_dim',256)))
        self.privileged=privileged
        self.fd=int(get(spec,'feature_dim',8))+(21 if privileged else 0)
        kw=dict(input_dim=[self.m,self.fd],agent_dim=self.n,int_vec_dim=int(get(spec,'int_attr_dim')),
                hidden_dim=self.h,vae_hidden_dim=int(get(config,'vae_hidden_dim',20)))
        self.actor=Actor(**kw); self.critic=Critic(**kw)

    def state_input(self,f):
        obs=f['obs']*f['move_valid'][...,None]
        if not self.privileged:
            return obs
        # Global and directed-neighbor movement means, current context and degree.
        valid=f['move_valid'][...,None]
        local=obs.sum(1)/valid.sum(1).clamp_min(1)
        global_=local.mean(0).expand(self.n,-1)
        adj=f['adj']; neighbor=adj@local/adj.sum(-1,keepdim=True).clamp_min(1)
        extra=torch.cat((global_,neighbor,f['context'],adj.sum(-1,keepdim=True)/max(1,self.n)),dim=-1)
        return torch.cat((obs,extra[:,None,:].expand(-1,self.m,-1)),dim=-1)

    def run(self,f,hidden,seed,critic=False,actions=None,zero_neighbor=False):
        h=None if hidden is None else hidden.to(f['obs'].device)
        devices=[f['obs'].device.index] if f['obs'].is_cuda else []
        with torch.random.fork_rng(devices=devices):
            # CPU and selected CUDA only; never reseed another worker/device.
            torch.random.default_generator.manual_seed(int(seed))
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(int(seed))
            args=(self.state_input(f).unsqueeze(0),f['phase'].unsqueeze(0),f['int_attr'].unsqueeze(0),
                  (~f['valid']).unsqueeze(0),h)
            if critic:
                neighbor=torch.zeros_like(f['obs'][...,0]) if zero_neighbor else neighbor_vector(f,actions)
                output=self.critic(*args,neighbor.unsqueeze(0),1,return_features=True)
            else:
                output=self.actor(*args,1,return_features=True)
        return (output[0][0],output[1],output[2][0],output[3][0],output[4][0],
                output[5].reshape(self.n,self.a,self.h))


def auxiliary(output, actions, target):
    n=len(actions); index=torch.arange(n,device=actions.device)
    prediction,mu,logvar=output[2][index,actions],output[3][index,actions],output[4][index,actions]
    reconstruction=(prediction-target.reshape(n,-1)).square().mean()
    # Native source uses summed latent KL and mean reconstruction; retain both.
    kl=-.5*(1+logvar-mu.square()-logvar.exp()).sum()
    return reconstruction,kl


def grad_norm(parameters):
    values=[p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.


def loss_grad_norm(loss,parameters):
    grads=torch.autograd.grad(loss,list(parameters),retain_graph=True,allow_unused=True)
    values=[g.detach().square().sum() for g in grads if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.
