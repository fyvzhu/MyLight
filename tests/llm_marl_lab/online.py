"""Native Unicorn traffic adaptations of MOSDT, CGRPA and MAGPIE.

Fresh complete episodes only. See ONLINE.md for objectives, adaptations and
controls. Evaluation deploys the local student; no teacher enters act decisions.
"""
import copy
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

try:
    from .native_policy import NativePolicy, auxiliary, cpu, frame_tensor, get, grad_norm, loss_grad_norm
except ImportError:
    from native_policy import NativePolicy, auxiliary, cpu, frame_tensor, get, grad_norm, loss_grad_norm


def _normalize(x):
    return (x-x.mean())/x.std(unbiased=False).clamp_min(1e-8)


def _corr(a,b):
    a=a.flatten().float(); b=b.flatten().float()
    a=a-a.mean(); b=b-b.mean()
    return float((a*b).mean()/(a.square().mean()*b.square().mean()).sqrt().clamp_min(1e-8))


class _Metrics:
    def __init__(self):
        self.data=defaultdict(list)
    def add(self,**items):
        for k,v in items.items():
            self.data[k].append(float(v.detach()) if torch.is_tensor(v) else float(v))
    def finish(self):
        result={k:float(np.mean(v)) for k,v in self.data.items()}
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError('Nonfinite learner diagnostics')
        return result


class _NativeLearner:
    offline=False
    def __init__(self,spec,config,device='cpu'):
        self.spec=copy.deepcopy(spec); self.config=copy.deepcopy(config); self.device=torch.device(device)
        self.native=NativePolicy(spec,config).to(self.device)
        self.actor=self.native.actor; self.critic=self.native.critic
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=get(config,'actor_lr',1e-4))
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=get(config,'critic_lr',2e-4))
        self.gamma=float(get(config,'gamma',.95)); self.lam=float(get(config,'gae_lambda',.98))
        self.clip=float(get(config,'clip_ratio',get(config,'ppo_clip',.2))); self.epochs=int(get(config,'ppo_epochs',6))
        self.chunk=int(get(config,'chunk_length',get(config,'chunk_size',16))); self.updates=0
        if min(self.epochs,self.chunk)<1:
            raise ValueError('ppo_epochs and chunk_size must be positive')

    def _seed(self):
        return int(torch.randint(0,2**31-1,()).item())

    @torch.no_grad()
    def act(self,frame,memory=None,epsilon=0.,evaluate=False):
        if not 0<=epsilon<=1:
            raise ValueError('epsilon must lie in [0,1]')
        f=frame_tensor(frame,self.device); memory=memory or {}
        seeds=dict(actor=self._seed(),critic=self._seed())
        out=self.native.run(f,memory.get('actor'),seeds['actor'])
        probs=out[0]; uniform=f['valid'].float()/f['valid'].sum(-1,keepdim=True)
        behavior=(1-epsilon)*probs+epsilon*uniform
        actions=probs.argmax(-1) if evaluate and get(self.config,'deterministic_eval',False) else Categorical(probs if evaluate else behavior).sample()
        value=self.native.run(f,memory.get('critic'),seeds['critic'],True,actions)
        info=dict(policy_probs=cpu(probs).numpy(),behavior_probs=cpu(behavior).numpy(),
                  logprob=cpu(Categorical(behavior).log_prob(actions)).numpy(),
                  old_values=cpu(value[0].squeeze(-1)).numpy(),native_seeds=seeds,
                  native_memory=cpu(memory),epsilon=float(epsilon),native_noise_replay=1.)
        new_memory=dict(actor=out[1].detach(),critic=value[1].detach())
        self._act_extra(f,actions,memory,new_memory,info)
        return cpu(actions).numpy(),new_memory,info

    def _act_extra(self,*args):
        pass

    def _reward_batches(self,episodes,metrics):
        return [torch.as_tensor(e['rewards'],dtype=torch.float32,device=self.device) for e in episodes]

    def _gae(self,rewards,values,terminated):
        adv=torch.zeros_like(rewards); running=torch.zeros_like(rewards[0])
        for t in reversed(range(len(rewards))):
            live=1-float(terminated[t])
            delta=rewards[t]+self.gamma*live*values[t+1]-values[t]
            running=delta+self.gamma*self.lam*live*running
            adv[t]=running
        return adv,adv+values[:-1]

    @torch.no_grad()
    def _prepare(self,episodes,rewards,metrics):
        prepared=[]
        initial=[]; initial_kl=[]
        for e,r in zip(episodes,rewards):
            if len(e['frames'])!=len(e['actions'])+1 or len(e['infos'])!=len(e['actions']):
                raise ValueError('Complete fresh episodes with act infos and T+1 frames required')
            if not len(e['actions']):
                raise ValueError('Empty episodes cannot train online learners')
            n=self.native.n
            if r.ndim==1: r=r[:,None].expand(-1,n)
            if r.shape!=(len(e['actions']),n):
                raise ValueError('Rewards must have shape T,N')
            values=torch.as_tensor(np.array([i['old_values'] for i in e['infos']]),device=self.device)
            final=frame_tensor(e['frames'][-1],self.device)
            final_info=e['infos'][-1]
            # Recompute final h once under its exact collection-time random seed.
            last=frame_tensor(e['frames'][-2],self.device)
            a=torch.as_tensor(e['actions'][-1],device=self.device).long()
            m=final_info['native_memory']; seeds=final_info['native_seeds']
            ao=self.native.run(last,m.get('actor'),seeds['actor'])
            co=self.native.run(last,m.get('critic'),seeds['critic'],True,a)
            final_actor=self.native.run(final,ao[1],0)
            bootstrap=self.native.run(final,co[1],1,True,final_actor[0].argmax(-1))[0].squeeze(-1)
            values=torch.cat((values,bootstrap[None]),0)
            terminated=e.get('terminated',np.zeros(len(e['actions']),bool))
            advantage,target=self._gae(r,values,terminated)
            p=dict(episode=e,rewards=r,advantage=advantage,targets=target)
            for t,info in enumerate(e['infos']):
                f=frame_tensor(e['frames'][t],self.device)
                out=self.native.run(f,info['native_memory'].get('actor'),info['native_seeds']['actor'])
                behavior=self._behavior(out[0],f,info)
                action=torch.as_tensor(e['actions'][t],device=self.device)
                old=torch.as_tensor(info['logprob'],device=self.device)
                ratio=(Categorical(behavior).log_prob(action)-old).exp()
                initial.append(ratio)
                oldprob=torch.as_tensor(info['behavior_probs'],device=self.device)
                initial_kl.append((oldprob*(oldprob.clamp_min(1e-12).log()-behavior.clamp_min(1e-12).log())).sum(-1))
            prepared.append(p)
        ratios=torch.cat(initial)
        metrics.add(initial_ratio_mean=ratios.mean(),initial_ratio_max_error=(ratios-1).abs().max(),
                    initial_kl=torch.cat(initial_kl).mean(),native_noise_replay=1.,fresh_episodes=len(episodes),
                    fresh_transitions=sum(len(e['actions']) for e in episodes))
        alladv=torch.cat([p['advantage'].flatten() for p in prepared]); mean=alladv.mean(); std=alladv.std(unbiased=False).clamp_min(1e-8)
        for p in prepared:
            p['policy_advantage']=(p['advantage']-mean)/std
        return prepared

    def _behavior(self,probs,f,info):
        eps=float(info.get('epsilon',0.))
        return (1-eps)*probs+eps*f['valid'].float()/f['valid'].sum(-1,keepdim=True)

    def _mechanism_prepare(self,prepared,metrics):
        pass

    def _extra_losses(self,*args):
        return None

    def _optimizers(self):
        return [('actor',self.actor_optimizer,list(self.actor.parameters())),
                ('critic',self.critic_optimizer,list(self.critic.parameters()))]

    def _aux_loss(self,reconstruction,kl):
        # Source auxiliary is PL_FACTOR*(mean reconstruction + summed KL).
        return float(get(self.config,'prediction_coef',2e-4))*reconstruction+float(get(self.config,'kl_coef',2e-4))*kl*self._batch_steps

    def learn(self,episodes):
        if not episodes:
            raise ValueError('Online learners need current-round episodes')
        metrics=_Metrics()
        rewards=self._reward_batches(episodes,metrics)
        prepared=self._prepare(episodes,rewards,metrics)
        self._mechanism_prepare(prepared,metrics)
        self._batch_steps=sum(len(e['actions']) for e in episodes)
        opts=self._optimizers()
        for epoch in range(self.epochs):
            for _,opt,_ in opts: opt.zero_grad(set_to_none=True)
            for p in prepared:
                e=p['episode']; length=len(e['actions'])
                for start in range(0,length,self.chunk):
                    stop=min(length,start+self.chunk)
                    memory={k:(v.to(self.device) if torch.is_tensor(v) else v)
                            for k,v in e['infos'][start]['native_memory'].items()}
                    loss_terms=[]; actor_latents=[]; critic_latents=[]
                    for t in range(start,stop):
                        f=frame_tensor(e['frames'][t],self.device)
                        nextf=frame_tensor(e['frames'][t+1],self.device)
                        info=e['infos'][t]; seeds=info['native_seeds']
                        actions=torch.as_tensor(e['actions'][t],device=self.device).long()
                        actor=self.native.run(f,memory.get('actor'),seeds['actor'])
                        critic=self.native.run(f,memory.get('critic'),seeds['critic'],True,actions)
                        memory.update(actor=actor[1],critic=critic[1])
                        dist=Categorical(self._behavior(actor[0],f,info))
                        oldlog=torch.as_tensor(info['logprob'],device=self.device)
                        logp=dist.log_prob(actions); ratio=(logp-oldlog).exp()
                        adv=p['policy_advantage'][t].detach()
                        policy=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv).mean()
                        value=F.mse_loss(critic[0].squeeze(-1),p['targets'][t].detach())
                        prediction,kl=auxiliary(actor,actions,self.native.state_input(nextf))
                        cpred,ckl=auxiliary(critic,actions,self.native.state_input(nextf))
                        entropy=dist.entropy().mean()
                        loss=policy+float(get(self.config,'value_coef',.5))*value-float(get(self.config,'entropy_coef',.002))*entropy
                        loss=loss+self._aux_loss(prediction,kl)+self._aux_loss(cpred,ckl)
                        extra=self._extra_losses(p,t,f,nextf,actions,actor,critic,memory,metrics)
                        if extra is not None: loss=loss+extra
                        loss_terms.append(loss)
                        index=torch.arange(len(actions),device=self.device)
                        actor_latents.append(actor[3][index,actions])
                        critic_latents.append(critic[3][index,actions])
                        oldprob=torch.as_tensor(info['behavior_probs'],device=self.device)
                        actualkl=(oldprob*(oldprob.clamp_min(1e-12).log()-dist.probs.clamp_min(1e-12).log())).sum(-1).mean()
                        metrics.add(policy_loss=policy,value_loss=value,entropy=entropy,approx_kl=(ratio-1-(logp-oldlog)).mean(),
                                    policy_kl=actualkl,clip_fraction=((ratio-1).abs()>self.clip).float().mean(),
                                    actor_prediction_loss=prediction,actor_kl_loss=kl,critic_prediction_loss=cpred,critic_kl_loss=ckl,
                                    advantage_mean=p['advantage'][t].mean(),return_mean=p['targets'][t].mean())
                        if epoch==0 and start==0 and t==0:
                            metrics.add(actor_prediction_grad_norm=loss_grad_norm(prediction,self.actor.parameters()),
                                        actor_kl_grad_norm=loss_grad_norm(kl,self.actor.parameters()),
                                        critic_prediction_grad_norm=loss_grad_norm(cpred,self.critic.parameters()),
                                        critic_kl_grad_norm=loss_grad_norm(ckl,self.critic.parameters()))
                    ac=self._contrastive(torch.stack(actor_latents))
                    cc=self._contrastive(torch.stack(critic_latents))
                    coefficient=float(get(self.config,'contrastive_coef',1e-5))
                    loss=torch.stack(loss_terms).mean()+coefficient*(ac+cc)
                    (loss*((stop-start)/self._batch_steps)).backward()
                    metrics.add(actor_contrastive_loss=ac,critic_contrastive_loss=cc,chunk_auxiliary_approximation=1.)
            for name,opt,params in opts:
                norm=grad_norm(params)
                if not np.isfinite(norm):
                    raise FloatingPointError(name+' nonfinite gradient')
                metrics.add(**{name+'_grad_norm':norm})
                nn.utils.clip_grad_norm_(params,float(get(self.config,'grad_clip',10.)))
                opt.step()
        metrics.add(policy_optimizer_steps=self.epochs,critic_optimizer_steps=self.epochs)
        self.updates+=1; metrics.add(updates=self.updates)
        return metrics.finish()

    def _contrastive(self,features):
        # Time-shuffled positives for the same junction, all other pairs negative.
        # Chunk-local bounded approximation to source's <=256-timestep matrix.
        t,n,d=features.shape
        originals=features.permute(1,0,2)
        shuffled=torch.stack([originals[i,torch.randperm(t,device=features.device)] for i in range(n)])
        x=F.normalize(originals.reshape(n*t,d),dim=-1)
        y=F.normalize(shuffled.reshape(n*t,d),dim=-1)
        positive=(x*y).sum(-1,keepdim=True)
        negatives=(x@y.T).masked_fill(torch.eye(n*t,device=features.device,dtype=torch.bool),-torch.inf)
        logits=torch.cat((positive,negatives),dim=1)/float(get(self.config,'contrastive_temperature',.2))
        return F.cross_entropy(logits,torch.zeros(n*t,device=features.device,dtype=torch.long))

    def state_dict(self):
        result=dict(native=cpu(self.native.state_dict()),actor_optimizer=cpu(self.actor_optimizer.state_dict()),
                    critic_optimizer=cpu(self.critic_optimizer.state_dict()),updates=self.updates,
                    algorithm=type(self).__name__,spec=cpu(self.spec),config=cpu(self.config))
        for name in self._extra_state_names():
            obj=getattr(self,name)
            result[name]=cpu(obj.state_dict()) if hasattr(obj,'state_dict') else cpu(obj)
        return result

    def _extra_state_names(self):
        return []

    def load_state_dict(self,state):
        if state.get('algorithm')!=type(self).__name__:
            raise ValueError('Checkpoint learner mismatch')
        self.native.load_state_dict(state['native'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.updates=int(state['updates'])
        for name in self._extra_state_names():
            obj=getattr(self,name)
            if hasattr(obj,'load_state_dict'): obj.load_state_dict(state[name])
            else: setattr(self,name,copy.deepcopy(state[name]))


class MOSDTLearner(_NativeLearner):
    """Privileged native teacher PPO + stopped, gated action/feature KD."""
    def __init__(self,spec,config,device='cpu'):
        super().__init__(spec,config,device)
        self.teacher=NativePolicy(spec,config,privileged=True).to(self.device)
        self.teacher_optimizer=torch.optim.Adam(self.teacher.actor.parameters(),lr=get(config,'actor_lr',1e-4))
        self.teacher_value_optimizer=torch.optim.Adam(self.teacher.critic.parameters(),lr=get(config,'critic_lr',2e-4))

    def _act_extra(self,f,actions,memory,new_memory,info):
        sa,sc=self._seed(),self._seed()
        a=self.teacher.run(f,memory.get('teacher_actor'),sa)
        c=self.teacher.run(f,memory.get('teacher_critic'),sc,True,actions)
        info.update(teacher_probs=cpu(a[0]).numpy(),teacher_logprob=cpu(Categorical(a[0]).log_prob(actions)).numpy(),
                    teacher_value=cpu(c[0].squeeze(-1)).numpy(),teacher_seeds=dict(actor=sa,critic=sc))
        new_memory.update(teacher_actor=a[1].detach(),teacher_critic=c[1].detach())

    @torch.no_grad()
    def act_teacher(self,frame,memory=None,epsilon=0.,evaluate=True):
        """Explicit diagnostic rollout only; never selected by student act."""
        f=frame_tensor(frame,self.device); memory=memory or {}
        out=self.teacher.run(f,memory.get('teacher_actor'),self._seed())
        probs=out[0]
        if epsilon: probs=(1-epsilon)*probs+epsilon*f['valid'].float()/f['valid'].sum(-1,keepdim=True)
        actions=probs.argmax(-1) if evaluate and get(self.config,'deterministic_eval',False) else Categorical(probs).sample()
        return cpu(actions).numpy(),dict(teacher_actor=out[1].detach()),dict(teacher_diagnostic=1.)

    @torch.no_grad()
    def _mechanism_prepare(self,prepared,metrics):
        for p in prepared:
            e=p['episode']; vals=torch.as_tensor(np.array([i['teacher_value'] for i in e['infos']]),device=self.device)
            last=e['infos'][-1]; f=frame_tensor(e['frames'][-2],self.device)
            m=last['native_memory']; seeds=last['teacher_seeds']
            actions=torch.as_tensor(e['actions'][-1],device=self.device).long()
            a=self.teacher.run(f,m.get('teacher_actor'),seeds['actor'])
            c=self.teacher.run(f,m.get('teacher_critic'),seeds['critic'],True,actions)
            final=frame_tensor(e['frames'][-1],self.device)
            fa=self.teacher.run(final,a[1],0)
            bootstrap=self.teacher.run(final,c[1],1,True,fa[0].argmax(-1))[0].squeeze(-1)
            values=torch.cat((vals,bootstrap[None]),0)
            team=p['rewards'].mean(-1,keepdim=True).expand_as(p['rewards'])
            advantage,targets=self._gae(team,values,e.get('terminated',np.zeros(len(vals),bool)))
            p['teacher_advantage']=_normalize(advantage); p['teacher_targets']=targets
            p['teacher_raw_advantage']=advantage
            metrics.add(teacher_return_target=targets.mean(),teacher_advantage=advantage.mean())

    def _extra_losses(self,p,t,f,nextf,actions,actor,critic,memory,metrics):
        info=p['episode']['infos'][t]; seeds=info['teacher_seeds']
        ta=self.teacher.run(f,memory.get('teacher_actor'),seeds['actor'])
        tc=self.teacher.run(f,memory.get('teacher_critic'),seeds['critic'],True,actions)
        memory.update(teacher_actor=ta[1],teacher_critic=tc[1])
        td=Categorical(ta[0]); tlog=td.log_prob(actions)
        old=torch.as_tensor(info['teacher_logprob'],device=self.device)
        behavior=torch.as_tensor(info['logprob'],device=self.device)
        correction=(old-behavior).exp().clamp(max=float(get(self.config,'teacher_importance_clip',2.)))
        ratio=(tlog-old).exp(); adv=p['teacher_advantage'][t]
        teacher_policy=-(correction*torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv)).mean()
        teacher_value=F.mse_loss(tc[0].squeeze(-1),p['teacher_targets'][t])
        pred,kl=auxiliary(ta,actions,self.teacher.state_input(nextf))
        cpred,ckl=auxiliary(tc,actions,self.teacher.state_input(nextf))
        teacherloss=teacher_policy+.5*teacher_value-float(get(self.config,'entropy_coef',.002))*td.entropy().mean()
        teacherloss=teacherloss+self._aux_loss(pred,kl)+self._aux_loss(cpred,ckl)
        tp=ta[0].detach(); sp=actor[0]
        confidence=tp.max(-1).values
        gate=((p['teacher_raw_advantage'][t]>0)&(confidence>=sp.detach().max(-1).values)&
              (confidence>1/f['valid'].sum(-1).float()+float(get(self.config,'teacher_confidence_margin',0.)))).float()
        action_kd=(tp*(tp.clamp_min(1e-12).log()-sp.clamp_min(1e-12).log())).sum(-1)
        valid=f['valid'][...,None]
        sfeature=(actor[5]*valid).sum(1)/valid.sum(1).clamp_min(1)
        tfeature=(ta[5].detach()*valid).sum(1)/valid.sum(1).clamp_min(1)
        feature_kd=(F.normalize(sfeature,dim=-1)-F.normalize(tfeature,dim=-1)).square().mean(-1)
        kd=(gate*(action_kd+feature_kd)).mean()*float(get(self.config,'distillation_coef',.5))
        if not get(self.config,'distillation_enabled',True): kd=kd*0
        metrics.add(teacher_policy_loss=teacher_policy,teacher_value_loss=teacher_value,
                    teacher_gate_fraction=gate.mean(),teacher_confidence=confidence.mean(),
                    teacher_importance_weight=correction.mean(),teacher_student_kl=action_kd.mean(),
                    distillation_loss=kd,teacher_estimated_advantage=p['teacher_raw_advantage'][t].mean(),
                    teacher_performance_measured=0.)
        return teacherloss+kd

    def _optimizers(self):
        return super()._optimizers()+[('teacher',self.teacher_optimizer,list(self.teacher.actor.parameters())),
                                      ('teacher_value',self.teacher_value_optimizer,list(self.teacher.critic.parameters()))]

    def _extra_state_names(self):
        return ['teacher','teacher_optimizer','teacher_value_optimizer']


class _JointQ(nn.Module):
    def __init__(self,n,a,h):
        super().__init__(); self.n=n; self.a=a
        self.net=nn.Sequential(nn.Linear(n*h+n*4+n*n+n*a,h*2),nn.ReLU(),nn.Linear(h*2,h),nn.ReLU(),nn.Linear(h,1))
    def forward(self,embedding,context,adj,actions):
        onehot=F.one_hot(actions,self.a).float()
        base=torch.cat((embedding.flatten(),context.flatten(),adj.flatten()))
        if actions.ndim==1:
            features=torch.cat((base,onehot.flatten()))
        else:
            features=torch.cat((base.unsqueeze(0).expand(actions.shape[0],-1),onehot.flatten(1)),dim=-1)
        return self.net(features).squeeze(-1)


class CGRPALearner(_NativeLearner):
    """Team-return joint Q, exact local counterfactuals, physical-service group KL."""
    def __init__(self,spec,config,device='cpu'):
        super().__init__(spec,config,device)
        self.joint_q=_JointQ(self.native.n,self.native.a,self.native.h).to(self.device)
        self.joint_q_optimizer=torch.optim.Adam(self.joint_q.parameters(),lr=get(config,'critic_lr',2e-4))

    def _reward_batches(self,episodes,metrics):
        rewards=super()._reward_batches(episodes,metrics)
        return [r.mean(-1,keepdim=True).expand_as(r) if r.ndim>1 else r for r in rewards]

    @staticmethod
    def enumerate_counterfactual(q,actions,probs,valid):
        actual=q(actions); advantages=[]; baselines=[]; count=0
        for i in range(len(actions)):
            values=[]; weights=[]
            for a in valid[i].nonzero(as_tuple=False).flatten():
                candidate=actions.clone(); candidate[i]=a
                values.append(q(candidate)); weights.append(probs[i,a]); count+=1
            w=torch.stack(weights); w=w/w.sum().clamp_min(1e-12)
            baseline=(torch.stack(values)*w).sum()
            advantages.append(actual-baseline); baselines.append(baseline)
        return torch.stack(advantages),torch.stack(baselines),count

    def _service_group(self,f,probs):
        # Shared semantics: fraction of real movements served (four bins) and
        # sign of served incoming-minus-downstream queue pressure (two bins).
        phase=f['phase']*f['move_valid'][:,None,:]
        frac=phase.sum(-1)/f['move_valid'].sum(-1,keepdim=True).clamp_min(1)
        pressure=(phase*(f['obs'][...,1]-f['obs'][...,2])[:,None,:]).sum(-1)
        bins=(frac*4).long().clamp(max=3)*2+(pressure>=0).long()
        density=torch.zeros((self.native.n,8),device=self.device).scatter_add(1,bins,probs)
        adj=f['adj']+torch.eye(self.native.n,device=self.device)
        group=adj@density/adj.sum(-1,keepdim=True).clamp_min(1)
        kl=(density*(density.clamp_min(1e-8).log()-group.clamp_min(1e-8).log())).sum(-1)
        return kl

    @torch.no_grad()
    def _q_embedding(self,e,t):
        info=e['infos'][t]; f=frame_tensor(e['frames'][t],self.device)
        actions=torch.as_tensor(e['actions'][t],device=self.device).long()
        out=self.native.run(f,info['native_memory'].get('critic'),info['native_seeds']['critic'],True,actions,True)
        mask=f['valid'][...,None]
        embedding=(out[5]*mask).sum(1)/mask.sum(1).clamp_min(1)
        return f,actions,embedding

    def _mechanism_prepare(self,prepared,metrics):
        # Q targets and PPO advantages optimize the same discounted team reward.
        # Native critic embeddings are frozen for this round's Q calibration.
        samples=[]
        for p in prepared:
            p['counterfactual']=[]
            for t in range(len(p['episode']['actions'])):
                f,a,embedding=self._q_embedding(p['episode'],t)
                samples.append((p,t,f,a,embedding,p['targets'][t].mean().detach()))
        for _ in range(int(get(self.config,'q_epochs',self.epochs))):
            for start in range(0,len(samples),self.chunk):
                block=samples[start:start+self.chunk]
                prediction=torch.stack([self.joint_q(emb,f['context'],f['adj'],a) for _,_,f,a,emb,_ in block])
                target=torch.stack([target for *_,target in block])
                loss=F.mse_loss(prediction,target)
                self.joint_q_optimizer.zero_grad(set_to_none=True); loss.backward()
                metrics.add(joint_q_loss=loss,joint_q_grad_norm=grad_norm(self.joint_q.parameters()))
                nn.utils.clip_grad_norm_(self.joint_q.parameters(),float(get(self.config,'grad_clip',10.)))
                self.joint_q_optimizer.step()
        predictions=[]; targets=[]; credits=[]
        with torch.no_grad():
            for p,t,f,a,embedding,target in samples:
                probs=torch.as_tensor(p['episode']['infos'][t]['policy_probs'],device=self.device)
                q=lambda candidate:self.joint_q(embedding,f['context'],f['adj'],candidate)
                # Build all legal replacements; each candidate holds every other action fixed.
                legal=f['valid'].nonzero(as_tuple=False)
                candidates=a.unsqueeze(0).expand(len(legal),-1).clone()
                candidates[torch.arange(len(legal),device=self.device),legal[:,0]]=legal[:,1]
                qvalues=q(torch.cat((a.unsqueeze(0),candidates),dim=0))
                actual=qvalues[0]; replacement=qvalues[1:]
                weights=probs[legal[:,0],legal[:,1]]
                baseline=torch.zeros(self.native.n,device=self.device).scatter_add_(0,legal[:,0],replacement*weights)
                cf=actual-baseline; count=len(legal)
                group=self._service_group(f,probs)
                credit=cf-float(get(self.config,'group_coef',.01))*group
                p['counterfactual'].append(credit); credits.append(credit)
                predictions.append(q(a)); targets.append(target)
                metrics.add(counterfactual_candidates=count,counterfactual_mean=cf.mean(),counterfactual_std=cf.std(unbiased=False),
                            counterfactual_baseline=baseline.mean(),group_service_kl=group.mean())
            preds=torch.stack(predictions); tgts=torch.stack(targets)
            metrics.add(joint_q_calibration_mse=F.mse_loss(preds,tgts),joint_q_return_correlation=_corr(preds,tgts))
            allcredit=torch.stack(credits); mean=allcredit.mean(); std=allcredit.std(unbiased=False).clamp_min(1e-8)
            for p in prepared:
                c=(torch.stack(p['counterfactual'])-mean)/std
                strength=float(get(self.config,'counterfactual_coef',.5)) if get(self.config,'counterfactual_enabled',True) else 0.
                p['policy_advantage']=p['policy_advantage']+strength*c

    def _extra_state_names(self):
        return ['joint_q','joint_q_optimizer']


class _RoleReward(nn.Module):
    def __init__(self,m,k,h):
        super().__init__()
        # Causal current state, physically selected phase, fixed role geometry.
        self.net=nn.Sequential(nn.Linear(m*8+m+k+6,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1))
    def forward(self,f,actions):
        n=len(actions); index=torch.arange(n,device=actions.device)
        phase=f['phase'][index,actions]
        geometry=f['int_attr'][index,actions]
        adj=f['adj']; mv=f['move_valid'].float()
        role=torch.stack((adj.sum(0),adj.sum(1),mv.sum(-1),f['valid'].float().sum(-1)),dim=-1)
        role=role/torch.tensor([max(1,n),max(1,n),mv.shape[-1],f['phase'].shape[1]],device=phase.device)
        role=torch.cat((role,(f['int_attr']*f['valid'][...,None]).sum((1,2))[:,None]/
                        (f['valid'].sum(-1)*f['int_attr'].shape[-1]).clamp_min(1)[:,None],
                        f['int_attr'].std((1,2),unbiased=False)[:,None]),dim=-1)
        return self.net(torch.cat(((f['obs']*mv[...,None]).flatten(1),phase,geometry,role),dim=-1)).squeeze(-1)


class MAGPIELearner(_NativeLearner):
    """Role-conditioned shared reward, delayed segment BT, frozen PPO reward."""
    def __init__(self,spec,config,device='cpu'):
        super().__init__(spec,config,device)
        self.reward_model=_RoleReward(self.native.m,int(get(spec,'int_attr_dim')),self.native.h).to(self.device)
        self.reward_optimizer=torch.optim.Adam(self.reward_model.parameters(),lr=get(config,'reward_lr',3e-4))
        self.reward_calibration=dict(raw_mean=0.,raw_std=1.,direct_mean=0.,direct_std=1.)

    @torch.no_grad()
    def consequence_score(self,start,end):
        s=frame_tensor(start,self.device); f=frame_tensor(end,self.device)
        valid=f['move_valid'].float(); denom=valid.sum(-1).clamp_min(1)
        incoming=(f['obs'][...,1]*valid).sum(-1)/denom
        downstream=(f['obs'][...,2]*valid).sum(-1)/denom
        local=-incoming-.5*downstream
        adj=f['adj']; neighbor=adj@incoming/adj.sum(-1).clamp_min(1)
        local=local-.25*neighbor
        if 'traffic_global' in f and 'traffic_global' in s:
            before=s['traffic_global'].float(); after=f['traffic_global'].float()
            completed=(after[1]-before[1]).clamp_min(0)
            pending=after[2]
            teleport=(after[3]-before[3]).clamp_min(0)
            debt=(after[4]-before[4]).clamp_min(0)
            pending_debt=(after[5]-before[5]).clamp_min(0)
            local=local+(completed-.5*pending-5*teleport-.01*debt-.02*pending_debt)/max(1,self.native.n)
        return local

    def _reward_batches(self,episodes,metrics):
        segments=[]; length=int(get(self.config,'segment_length',5))
        if length<1: raise ValueError('segment_length must be positive')
        for e in episodes:
            for start in range(0,len(e['actions']),length):
                stop=min(len(e['actions']),start+length)
                # Outcome after the segment plus a delayed lookahead, when available.
                future=min(len(e['actions']),stop+int(get(self.config,'preference_delay',2)))
                score=self.consequence_score(e['frames'][start],e['frames'][future])
                segments.append((e,start,stop,score))
        # Bound preference work without retaining an unbounded replay buffer.
        maxpairs=int(get(self.config,'preference_max_pairs',128))
        pairs=[]
        for i in range(len(segments)):
            for j in range(i+1,len(segments)):
                # Pair equal lengths to avoid an implicit preference for duration.
                if segments[i][2]-segments[i][1]==segments[j][2]-segments[j][1]:
                    pairs.append((segments[i],segments[j]))
        if len(pairs)>maxpairs:
            selection=torch.randperm(len(pairs))[:maxpairs].tolist()
            pairs=[pairs[i] for i in selection]
        def prediction(seg):
            e,start,stop,_=seg
            values=[]
            for t in range(start,stop):
                f=frame_tensor(e['frames'][t],self.device)
                actions=torch.as_tensor(e['actions'][t],device=self.device).long()
                values.append(self.reward_model(f,actions))
            return torch.stack(values).sum(0)
        for _ in range(int(get(self.config,'preference_epochs',6))):
            for start in range(0,len(pairs),int(get(self.config,'preference_batch_size',8))):
                block=pairs[start:start+int(get(self.config,'preference_batch_size',8))]
                logits=[]; labels=[]; globals_=[]; global_labels=[]
                for a,b in block:
                    pa,pb=prediction(a),prediction(b)
                    difference=a[3]-b[3]
                    label=torch.where(difference.abs()<1e-6,torch.full_like(difference,.5),(difference>0).float())
                    logits.append(pa-pb); labels.append(label)
                    globals_.append((pa-pb).mean())
                    d=difference.mean()
                    global_labels.append(torch.where(d.abs()<1e-6,torch.full_like(d,.5),(d>0).float()))
                logits=torch.stack(logits); labels=torch.stack(labels)
                g=torch.stack(globals_); gl=torch.stack(global_labels)
                local_loss=F.binary_cross_entropy_with_logits(logits,labels)
                alignment=F.binary_cross_entropy_with_logits(g,gl)
                loss=local_loss+float(get(self.config,'reward_alignment_coef',1.))*alignment+1e-4*logits.square().mean()
                self.reward_optimizer.zero_grad(set_to_none=True); loss.backward()
                metrics.add(reward_grad_norm=grad_norm(self.reward_model.parameters()),preference_loss=loss,
                            preference_accuracy=((logits>0)==(labels>.5)).float().mean(),
                            preference_global_accuracy=((g>0)==(gl>.5)).float().mean(),reward_global_alignment_loss=alignment)
                nn.utils.clip_grad_norm_(self.reward_model.parameters(),10.); self.reward_optimizer.step()
        metrics.add(preference_pairs=len(pairs),preference_segments=len(segments),reward_labels_delayed=1.)
        direct=super()._reward_batches(episodes,metrics); learned=[]
        with torch.no_grad():
            for e in episodes:
                values=[]
                for t in range(len(e['actions'])):
                    f=frame_tensor(e['frames'][t],self.device)
                    a=torch.as_tensor(e['actions'][t],device=self.device).long()
                    values.append(self.reward_model(f,a))
                learned.append(torch.stack(values))
            raw=torch.cat(learned); d=torch.cat([r[:,None].expand(-1,self.native.n) if r.ndim==1 else r for r in direct])
            c=dict(raw_mean=float(raw.mean()),raw_std=float(raw.std(unbiased=False).clamp_min(1e-6)),
                   direct_mean=float(d.mean()),direct_std=float(d.std(unbiased=False).clamp_min(1e-6)))
            self.reward_calibration=c
            calibrated=[((r-c['raw_mean'])/c['raw_std']).clamp(-5,5)*c['direct_std']+c['direct_mean'] for r in learned]
            # Mean is a positive monotonic global aggregation of local rewards.
            aligned=[r.mean(-1,keepdim=True).expand_as(r) for r in calibrated]
            mode=get(self.config,'reward_mode','learned')
            if mode not in ('learned','direct','delayed_rule'):
                raise ValueError('reward_mode must be learned, direct or delayed_rule')
            if mode=='direct':
                result=direct
            elif mode=='delayed_rule':
                result=[]
                for e in episodes:
                    r=torch.stack([self.consequence_score(e['frames'][t],e['frames'][min(t+2,len(e['actions']))])
                                   for t in range(len(e['actions']))])
                    result.append(r.mean(-1,keepdim=True).expand_as(r))
            else:
                mix=float(get(self.config,'preference_mix',.25))
                if not 0<=mix<=1: raise ValueError('preference_mix must lie in [0,1]')
                original=[r if r.ndim>1 else r[:,None].expand(-1,self.native.n) for r in direct]
                result=[(1-mix)*d+mix*l for d,l in zip(original,aligned)]
            metrics.add(preference_mix=float(get(self.config,'preference_mix',.25)) if mode=='learned' else 0.,
                        learned_reward_mean=torch.cat(aligned).mean(),direct_reward_mean=d.mean(),
                        learned_direct_reward_correlation=_corr(torch.cat(calibrated),d),
                        learned_direct_reward_mse=F.mse_loss(torch.cat(calibrated),d),
                        reward_calibration_raw_std=c['raw_std'],reward_calibration_direct_std=c['direct_std'],
                        reward_frozen_per_batch=1.,reward_mode_direct=float(mode=='direct'),
                        reward_global_local_correlation=_corr(torch.cat(calibrated),torch.cat(aligned)),
                        reward_global_local_variance=torch.cat(calibrated).var(-1,unbiased=False).mean())
        return result

    def _extra_state_names(self):
        return ['reward_model','reward_optimizer','reward_calibration']
