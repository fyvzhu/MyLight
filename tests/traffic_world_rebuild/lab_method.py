"""Four declared reconstructions plus a head-only attribution control."""
import json
import os
from pathlib import Path
import torch
from torch import nn
from engine_method import BaseMethod
from world_aux import World,selected,objective,gradients


class WorldMethod(BaseMethod):
    name='unicorn'

    def attach(self,model):
        self.cfg=json.loads((Path(os.environ['UNICORN_LAB_STUDY'])/'protocol.json').read_text())['world']
        # Real Ray workers have independent modules. CPU smoke transports share
        # this singleton; constructing their local models must not reset the
        # root learner's restored optimizer schedule and mechanism clock.
        if not hasattr(self,'coefficients'):
            self.coefficients={};self.steps=0
        if self.name=='unicorn':return
        with torch.random.fork_rng(devices=[]):
            # Seed CPU initialization only; torch.manual_seed also touches CUDA streams.
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(self.cfg['initialization_seed']).get_state())
            model.world=World(model,self.name,self.cfg)
        if self.name=='actor_context':
            model.actor_network.policy_layer[0].register_forward_pre_hook(model.world.actor_context)

    def prepare(self,model,extra,window):
        self.extra=extra;self.stats={};self.target=None
        if self.name=='unicorn':return
        phi=extra['world_phi']
        self.stats.update(target_samples=int(phi.shape[0]*phi.shape[1]),
            reward_channel_mean=float(phi[...,0].mean()),actual_discharge_mean=float(phi[...,3].mean()),
            teleport_exit_mean=float(phi[...,4].mean()))
        self.target=phi.detach()
        if self.name!='critic_successor':return
        from parameters import NETWORK_PARAMS
        w=model.world;device=phi.device;devices=[device.index or 0] if device.type=='cuda' else []
        with torch.no_grad(),torch.random.fork_rng(devices=devices):
            w.target_critic.eval();w.target_head.eval()
            obs=extra['world_full_obs'];n=obs.shape[1];meta=n//model.agent_dim
            result=w.target_critic(obs,extra['world_full_phase'],extra['world_full_attrs'],extra['world_full_mask'],
                None,extra['world_full_neighbor'],meta,return_features=True)
            latent=torch.cat([result[-1].reshape(obs.shape[0],n,5,-1),result[3]],-1)[1:]
            features=torch.cat([latent,extra['world_next_features']],-1)
            predicted=w.target_head(features)
            policy=extra['world_next_policy']
            if not torch.allclose(policy.sum(-1),torch.ones_like(policy[...,0]),atol=1e-5):raise ValueError('Invalid behavior policy target')
            successor=(predicted*policy[...,None]).sum(-2)
            gamma=NETWORK_PARAMS.GAMMA
            self.target=((1-gamma)*phi+gamma*successor).detach()
        self.stats['successor_gamma']=gamma

    def _combine(self,model,native,anchor,prediction,detached_prediction,target,params,role,gamma):
        weight=self.cfg['conservation_weight'];stock=self.extra['world_stock']
        loss,mse,balance=objective(prediction,target,stock,gamma,weight)
        detached_loss,_,_=objective(detached_prediction,target,stock,gamma,weight)
        applied=0.
        if self.name!='head_only':
            g=gradients(anchor,params);a=gradients(loss,params)
            gn=float(g.norm());an=float(a.norm())
            if not torch.isfinite(g).all() or not torch.isfinite(a).all() or not torch.isfinite(loss):raise FloatingPointError('Invalid world loss/gradient')
            if role not in self.coefficients and min(gn,an)>1e-12:
                self.coefficients[role]=min(1.,self.cfg['gradient_cap']*gn/an)
            applied=min(self.coefficients.get(role,0.),self.cfg['gradient_cap']*gn/an) if an>1e-12 else 0.
            ratio=applied*an/gn if gn>1e-12 else 0.
            self.stats[role+'_aux_ratio_max']=max(self.stats.get(role+'_aux_ratio_max',0.),ratio)
            self.stats[role+'_gradient_cosine']=float(torch.nn.functional.cosine_similarity(g,a,dim=0)) if min(gn,an)>1e-12 else None
        self.stats.update({role+'_world_loss':float(loss.detach()),role+'_world_mse':float(mse.detach()),
                           role+'_conservation_mse':float(balance.detach()),role+'_body_coefficient':applied})
        # Heads receive the full supervised gradient; native representations get only the capped part.
        return native+applied*loss+(1-applied)*detached_loss

    def critic_loss(self,model,native,anchor,deterministic,mu,actions):
        if self.name=='unicorn':return native
        from parameters import NETWORK_PARAMS
        w=model.world;w.critic_opt.zero_grad()
        latent=selected(deterministic.reshape(*actions.shape,5,-1),actions)
        z=torch.cat([latent,mu],-1)
        if w.transport:z=torch.cat([z,selected(self.extra['world_features'],actions)],-1)
        pred=w.critic_head(z);detached=w.critic_head(z.detach())
        gamma=NETWORK_PARAMS.GAMMA if self.name=='critic_successor' else 0.
        return self._combine(model,native,anchor,pred,detached,self.target,list(model.critic_network.parameters()),'critic',gamma)

    def actor_loss_world(self,model,native,anchor,actions):
        if self.name!='actor_context':return native
        w=model.world;w.actor_opt.zero_grad()
        prediction=w.actor_prediction.reshape(*actions.shape,5,10)
        detached=w.actor_head(w.actor_input.detach()).reshape(*actions.shape,5,10)
        self.stats['actor_context_relative_norm']=w.context_relative_norm
        return self._combine(model,native,anchor,selected(prediction,actions),selected(detached,actions),
            self.extra['world_phi'],list(model.actor_network.parameters()),'actor',0.)

    def step_actor(self,model):
        if self.name=='actor_context':
            w=model.world;torch.nn.utils.clip_grad_norm_([*w.actor_head.parameters(),*w.projector.parameters()],1.)
            w.actor_opt.step()

    def step_critic(self,model):
        if self.name!='unicorn':
            torch.nn.utils.clip_grad_norm_(model.world.critic_head.parameters(),1.);model.world.critic_opt.step()

    def after_update(self,model):
        self.steps+=1
        if self.name=='critic_successor':
            decay=self.cfg['ema_decay'];w=model.world
            with torch.no_grad():
                for target,source in [(w.target_critic,model.critic_network),(w.target_head,w.critic_head)]:
                    for t,s in zip(target.parameters(),source.parameters()):t.mul_(decay).add_(s,alpha=1-decay)
        self.target=None

    def extra_state(self,model):
        if self.name=='unicorn':return dict(world_steps=self.steps)
        w=model.world
        return dict(world_steps=self.steps,coefficients=self.coefficients,critic_head_optimizer=w.critic_opt.state_dict(),
                    actor_head_optimizer=w.actor_opt.state_dict() if w.actor_opt is not None else None)

    def restore_extra(self,model,state):
        self.steps=state['world_steps']
        if self.name=='unicorn':return
        self.coefficients=state['coefficients'];model.world.critic_opt.load_state_dict(state['critic_head_optimizer'])
        if model.world.actor_opt is not None:model.world.actor_opt.load_state_dict(state['actor_head_optimizer'])
