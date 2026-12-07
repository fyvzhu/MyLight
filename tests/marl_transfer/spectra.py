"""Traffic SPECTra: masked entity attention, phase Q and invariant monotonic mixing.

Retains off-policy recurrent value decomposition, Double-Q and TD(lambda).
Traffic phases are sets of movements, not original game's entity-target actions.
This is an adaptation, not an exact reproduction of the source experiments.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tensor(value, device, dtype=torch.float32):
    return torch.as_tensor(value, device=device, dtype=dtype)


class EntityQ(nn.Module):
    def __init__(self, hidden):
        super().__init__(); self.hidden=hidden
        self.entity=nn.Sequential(nn.Linear(8,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
        self.query=nn.Linear(hidden+4,hidden)
        self.key=nn.Linear(hidden,hidden);self.value=nn.Linear(hidden,hidden)
        self.gru=nn.GRUCell(hidden+4,hidden)
        self.phase=nn.Linear(hidden,hidden)
        self.head=nn.Sequential(nn.Linear(hidden*3+2,hidden),nn.ReLU(),nn.Linear(hidden,1))

    def frame(self, frame, memory=None):
        device=next(self.parameters()).device
        obs=tensor(frame['obs'],device); mask=tensor(frame['move_valid'],device,torch.bool)
        phase=tensor(frame['phase'],device)*mask[:,None,:]
        context=tensor(frame['context'],device)
        if not mask.any(-1).all():raise ValueError('Every agent needs a valid movement')
        obs=obs.masked_fill(~mask[...,None],0.)
        entity=self.entity(obs)
        pooled=(entity*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True)
        query=self.query(torch.cat((pooled,context),-1))
        scores=(self.key(entity)*query[:,None,:]).sum(-1)/math.sqrt(self.hidden)
        attention=scores.masked_fill(~mask,-1e9).softmax(-1)
        read=(attention[...,None]*self.value(entity)).sum(-2)
        h=self.gru(torch.cat((read,context),-1),memory)
        weights=phase/phase.sum(-1,keepdim=True).clamp_min(1.)
        served=torch.einsum('nam,nmh->nah',weights,entity)
        counts=phase.sum(-1,keepdim=True)/mask.sum(-1)[:,None,None]
        current=(phase*tensor(frame['obs'],device)[:,None,:,0]).sum(-1,keepdim=True)
        current=current/phase.sum(-1,keepdim=True).clamp_min(1.)
        features=torch.cat((h[:,None,:].expand_as(served),self.phase(served),
                            pooled[:,None,:].expand_as(served),counts,current),-1)
        q=self.head(features).squeeze(-1)
        return q.masked_fill(~tensor(frame['valid'],device,torch.bool),-1e9),h

    def unroll(self, frames):
        qs=[];hs=[];memory=None
        for frame in frames:
            q,memory=self.frame(frame,memory);qs.append(q);hs.append(memory)
        return torch.stack(qs),torch.stack(hs)


class SetMixer(nn.Module):
    """Set-attention hypernetwork with attention pooling and positive weights.

    Shared MAB/PMA layers replace source game-specific ally/enemy splits, while
    preserving an equivariant set representation and invariant monotonic mixing.
    """
    def __init__(self, hidden):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(12,hidden),nn.ReLU())
        heads=4 if hidden%4==0 else 1
        self.set_attention=nn.MultiheadAttention(hidden,heads,dropout=0.,batch_first=True)
        self.norm=nn.LayerNorm(hidden)
        self.pool_query=nn.Parameter(torch.randn(1,1,hidden)*.02)
        self.pool_attention=nn.MultiheadAttention(hidden,heads,dropout=0.,batch_first=True)
        self.w1=nn.Linear(hidden*2,hidden);self.b1=nn.Linear(hidden,hidden)
        self.w2=nn.Linear(hidden,hidden);self.bias=nn.Linear(hidden,1)

    def forward(self, q, frames):
        device=q.device
        states=[]
        for frame in frames:
            mask=tensor(frame['move_valid'],device)
            obs=tensor(frame['obs'],device).masked_fill(~mask.bool()[...,None],0.)
            states.append(torch.cat(((obs*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True),
                                     tensor(frame['context'],device)),-1))
        state=self.state(torch.stack(states))
        attended,_=self.set_attention(state,state,state,need_weights=False)
        state=self.norm(state+attended)
        pooled,_=self.pool_attention(self.pool_query.expand(len(frames),-1,-1),state,state,need_weights=False)
        pooled=pooled.squeeze(1)
        combined=torch.cat((state,pooled[:,None,:].expand_as(state)),-1)
        w1=F.softplus(self.w1(combined))/q.shape[-1]
        mid=F.elu((q[...,None]*w1).sum(-2)+self.b1(pooled))
        return (mid*F.softplus(self.w2(pooled))).sum(-1)/mid.shape[-1]+self.bias(pooled).squeeze(-1)


class Learner:
    def __init__(self,spec,config,device='cpu'):
        self.spec=dict(spec);self.config=dict(config);self.device=torch.device(device)
        h=config.get('hidden_dim',spec.get('hidden_dim',64))
        self.net=EntityQ(h).to(device);self.mixer=SetMixer(h).to(device)
        self.target=copy.deepcopy(self.net);self.target_mixer=copy.deepcopy(self.mixer)
        self.parameters=list(self.net.parameters())+list(self.mixer.parameters())
        self.optimizer=torch.optim.Adam(self.parameters,lr=config.get('lr',3e-4))
        self.updates=0

    def act(self,frame,memory=None,epsilon=0.,evaluate=False):
        with torch.no_grad():
            q,h=self.net.frame(frame,memory)
            actions=q.argmax(-1)
            if epsilon>0 and not evaluate:
                valid=tensor(frame['valid'],self.device)
                random=torch.multinomial(valid,1).squeeze(-1)
                actions=torch.where(torch.rand(len(actions),device=self.device)<epsilon,random,actions)
        return actions.cpu().numpy(),h,dict(q_mean=float(q[q>-1e8].mean()),
            q_spread=float(q.masked_fill(q<-1e8,float('nan')).nanmean(-1).std(unbiased=False)))

    def learn(self,episodes):
        losses=[];errors=[];values=[];targets=[]
        for ep in episodes:
            q,_=self.net.unroll(ep['frames']);actions=tensor(ep['actions'],self.device,torch.long)
            chosen=q[:-1].gather(-1,actions[...,None]).squeeze(-1)
            joint=self.mixer(chosen,ep['frames'][:-1])
            with torch.no_grad():
                tq,_=self.target.unroll(ep['frames'])
                greedy=q.detach().argmax(-1)
                nextq=tq.gather(-1,greedy[...,None]).squeeze(-1)
                bootstrap=self.target_mixer(nextq,ep['frames'])
                reward=tensor(ep['rewards'],self.device).mean(-1)
                discount=self.config.get('gamma',.95)**(tensor(ep['dt'],self.device)/15.)
                discount=discount*(1-tensor(ep['terminated'],self.device))
                lam=self.config.get('td_lambda',.8);ret=bootstrap[-1];returns=[]
                for t in reversed(range(len(reward))):
                    ret=reward[t]+discount[t]*((1-lam)*bootstrap[t+1]+lam*ret)
                    returns.append(ret)
                target=torch.stack(returns[::-1])
            losses.append(F.smooth_l1_loss(joint,target));errors.append((joint-target).abs().mean().detach())
            values.append(joint.detach().mean());targets.append(target.mean())
        loss=torch.stack(losses).mean()
        self.optimizer.zero_grad();loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.parameters,self.config.get('grad_clip',10.))
        if not torch.isfinite(grad):raise FloatingPointError('Nonfinite SPECTra gradient')
        self.optimizer.step();self.updates+=1
        if self.updates%self.config.get('target_interval',50)==0:
            self.target.load_state_dict(self.net.state_dict());self.target_mixer.load_state_dict(self.mixer.state_dict())
        return dict(loss=float(loss.detach()),td_abs=float(torch.stack(errors).mean()),
                    q_mean=float(torch.stack(values).mean()),target_mean=float(torch.stack(targets).mean()),
                    grad_norm=float(grad),learner_updates=self.updates)

    def state_dict(self):
        return dict(net=self.net.state_dict(),mixer=self.mixer.state_dict(),target=self.target.state_dict(),
                    target_mixer=self.target_mixer.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates)

    def load_state_dict(self,state):
        for name in ('net','mixer','target','target_mixer'):getattr(self,name).load_state_dict(state[name])
        self.optimizer.load_state_dict(state['optimizer']);self.updates=state['updates']
