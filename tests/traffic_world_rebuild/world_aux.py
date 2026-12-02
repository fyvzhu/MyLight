"""Small traffic outcome models, never a separate action selector."""
import copy
import torch
from torch import nn


class World(nn.Module):
    def __init__(self,model,name,cfg):
        super().__init__();self.name=name;self.cfg=cfg
        self.transport=name in ('critic_transport','critic_successor')
        width=model.critic_network.value_layer[0].in_features
        self.critic_head=nn.Sequential(nn.Linear(width+(40 if self.transport else 0),64),nn.SiLU(),nn.Linear(64,10))
        self.critic_opt=torch.optim.Adam(self.critic_head.parameters(),lr=model.critic_lr)
        self.actor_opt=None
        if name=='critic_successor':
            self.target_critic=copy.deepcopy(model.critic_network).requires_grad_(False).eval()
            self.target_head=copy.deepcopy(self.critic_head).requires_grad_(False).eval()
        if name=='actor_context':
            awidth=model.actor_network.policy_layer[0].in_features
            self.actor_head=nn.Sequential(nn.Linear(awidth,64),nn.SiLU(),nn.Linear(64,10))
            self.projector=nn.Linear(10,awidth)
            nn.init.zeros_(self.projector.weight);nn.init.zeros_(self.projector.bias)
            self.actor_opt=torch.optim.Adam([*self.actor_head.parameters(),*self.projector.parameters()],lr=model.actor_lr)

    def actor_context(self,module,args):
        x=args[0];self.actor_input=x;self.actor_prediction=self.actor_head(x)
        delta=self.cfg['context_bound']*torch.tanh(self.projector(self.actor_prediction))
        self.context_relative_norm=float(delta.detach().norm()/x.detach().norm().clamp_min(1e-12))
        return (x+delta,*args[1:])


def selected(values,actions):
    return values.gather(2,actions[...,None,None].expand(*actions.shape,1,values.shape[-1])).squeeze(2)


def conservation(prediction,stock,gamma):
    # For normalized discounted successors, flow balance has the (1-gamma) factor.
    return (1-gamma)*(prediction[...,1]-stock)-prediction[...,2]+prediction[...,3]+prediction[...,4]


def objective(prediction,target,stock,gamma,weight):
    error=(prediction-target).square().mean()
    balance=conservation(prediction,stock,gamma).square().mean()
    return error+weight*balance,error,balance


def gradients(loss,params):
    values=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,values)])
