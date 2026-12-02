"""Test-only Actor Free Nats and traffic-grounded TD prediction.

This is not full DreamerV3 or TD-JEPA. No clustering, routing or MoE is used.
Predict normalized discounted FUTURE TRAFFIC CHANNELS rather than arbitrary
next-phase latents. Only executed actions are supervised; EMA next actions
come from the sampled behavior trajectory and are never policy inputs.
"""
import ast
import copy
import inspect
import math
import textwrap

import torch
from torch import nn
from torch.nn import functional as F
from support import old_mechanism

_old = old_mechanism()
selected_mu, select_phase = _old.selected_mu, _old.select_phase
validate_sequence, vector_grads = _old.validate_sequence, _old.vector_grads

METHODS = ('baseline', 'free_nats', 'traffic_td', 'combined')
DEFAULTS = dict(latent_dim=20, free_nats=.1, td_discount=.5, ema_decay=.99,
                initial_gradient_ratio=.05, initialization_seed=91831,
                coefficient_bounds=[1e-8, 1.], learning_rate=2e-4)


def traffic_features(obs):
    if obs.shape[-1] != 8:
        raise ValueError('Traffic TD currently requires V1 observations')
    # No activation bit, topology flag, future action or future reward in phi.
    # Native /10 stopped/moving counts and occupancy fractions, in movement order.
    return obs[..., 1:7].reshape(*obs.shape[:-2], -1)


class Auxiliary:
    def __init__(self, actor, method, config):
        if method not in METHODS or set(config) != set(DEFAULTS):
            raise ValueError('Unknown arm or auxiliary configuration')
        if (config['latent_dim'] != 20 or not 0 <= config['td_discount'] < 1
                or not 0 <= config['ema_decay'] < 1 or config['free_nats'] < 0
                or not 0 < config['initial_gradient_ratio'] <= 1
                or not all(math.isfinite(float(v)) for k,v in config.items() if k!='coefficient_bounds')):
            raise ValueError('Invalid traffic auxiliary configuration')
        self.actor, self.method, self.config = actor, method, dict(config)
        self.active = method in ('traffic_td','combined')
        self.free = method in ('free_nats','combined')
        self.coefficient = None
        self.completed_updates, self.epoch, self.last, self.batch = 0, 0, {}, None
        if actor.vae_hidden_dim != config['latent_dim']:
            raise ValueError('Preserve original ISR dimension')
        if self.active:
            # Initialize on CPU before to(device), without perturbing sampling RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config['initialization_seed'])
                self.predictor = nn.Sequential(nn.Linear(actor.vae_hidden_dim+actor.flat_phase_vec_dim,64),
                    nn.SiLU(), nn.Linear(64,actor.input_dim[0]*6))
            self.target_isr = _old.TargetISR(actor)
            self.target_predictor = copy.deepcopy(self.predictor)
            for module in self.targets():
                module.requires_grad_(False).eval()
            self.optimizer = torch.optim.Adam(self.predictor.parameters(),lr=config['learning_rate'])

    def targets(self):
        return self.target_isr, self.target_predictor

    def to(self, device):
        if self.active:
            for module in (self.predictor,*self.targets()):
                module.to(device)
        return self

    def isr_parameters(self):
        return [*self.actor.linear_vae.parameters(),*self.actor.linear_mean.parameters()]

    def begin(self, buffers, device):
        self.epoch = 0
        self._max_ratio = 0.
        self.batch = [x.to(device) for x in buffers[:8]]
        obs, actions, _, mask, phase, attrs, next_obs, _ = self.batch
        validate_sequence(obs,next_obs,phase,attrs,mask,actions)

    def vae(self, native, prediction, mu, logvar, target):
        if not self.free:
            return native
        kl = -.5*(1+logvar-mu.square()-logvar.exp()).sum(-1)
        # Count-preserving SUM. Free Nats is per complete 20-D vector.
        return F.mse_loss(prediction,target.reshape_as(prediction))+kl.clamp_min(self.config['free_nats']).sum()

    def prediction_loss(self):
        obs,actions,_,mask,phase,attrs,next_obs,_ = self.batch
        mu = selected_mu(self.actor,obs[:-1],phase[:-1],attrs[:-1],actions[:-1])
        current_phase = select_phase(phase[:-1],actions[:-1])
        predicted = self.predictor(torch.cat((mu,current_phase),-1))
        with torch.no_grad():
            next_mu = selected_mu(self.target_isr,next_obs[:-1],phase[1:],attrs[1:],actions[1:])
            future = self.target_predictor(torch.cat((next_mu,select_phase(phase[1:],actions[1:])), -1))
            gamma = self.config['td_discount']
            desired = (1-gamma)*traffic_features(next_obs[:-1])+gamma*future
        return F.mse_loss(predicted,desired)

    def add(self,base,policy,vae,contrastive,mu,logvar):
        diagnostic = self.epoch == 0 and (self.completed_updates<10 or (self.completed_updates+1)%50==0)
        params = self.isr_parameters()
        if diagnostic:
            self.last = _old.representation_stats(mu,logvar)
            for name,loss in (('ppo',policy),('vae',vae),('contrastive',contrastive),('base',base)):
                self.last[f'{name}_isr_grad_norm'] = float(vector_grads(loss,params).norm())
        if not self.active:
            self.epoch += 1
            return base
        self.optimizer.zero_grad()
        loss = self.prediction_loss()
        gp, ga = vector_grads(policy,params), vector_grads(loss,params)
        pn, an = float(gp.norm()), float(ga.norm())
        if not torch.isfinite(loss) or not torch.isfinite(gp).all() or not torch.isfinite(ga).all():
            raise FloatingPointError('Nonfinite traffic TD objective/gradient')
        budget = self.config['initial_gradient_ratio']
        if self.coefficient is None:
            if min(pn,an)<=1e-12:
                raise ValueError('Cannot calibrate zero initial PPO/auxiliary gradient')
            lo,hi = self.config['coefficient_bounds']
            self.coefficient = min(hi,max(lo,budget*pn/an))
        # A fixed initial ceiling plus an EVERY-EPOCH cap against PPO alone.
        # This can become zero; do not force a lower bound that violates the cap.
        applied = min(self.coefficient,budget*pn/an) if an>1e-12 else 0.
        ratio = applied*an/pn if pn>1e-12 else 0.
        self._max_ratio = max(self._max_ratio,ratio)
        self.last.update(prediction_loss=float(loss.detach()),coefficient=self.coefficient,
            applied_coefficient=applied,aux_to_ppo_gradient_ratio=ratio,
            max_epoch_aux_to_ppo_gradient_ratio=self._max_ratio,
            gradient_cosine_ppo=float(F.cosine_similarity(gp,ga,dim=0)) if min(pn,an)>1e-12 else None)
        self.epoch += 1
        return base+applied*loss

    def step(self):
        if self.active:
            torch.nn.utils.clip_grad_norm_(self.predictor.parameters(),10.,error_if_nonfinite=True)
            self.optimizer.step()

    @torch.no_grad()
    def finish(self):
        if self.active:
            decay = self.config['ema_decay']
            for name in ('normalization','linear_vae','linear_mean'):
                for t,s in zip(getattr(self.target_isr,name).parameters(),getattr(self.actor,name).parameters()):
                    t.mul_(decay).add_(s,alpha=1-decay)
            for t,s in zip(self.target_predictor.parameters(),self.predictor.parameters()):
                t.mul_(decay).add_(s,alpha=1-decay)
        self.completed_updates += 1
        self.batch = None

    def state_dict(self):
        state = dict(method=self.method,config=self.config,coefficient=self.coefficient,
                     completed_updates=self.completed_updates)
        if self.active:
            for name in ('predictor','target_isr','target_predictor','optimizer'):
                state[name] = getattr(self,name).state_dict()
        return state

    def load_state_dict(self,state):
        if state['method']!=self.method or state['config']!=self.config:
            raise ValueError('Auxiliary checkpoint protocol mismatch')
        self.coefficient,self.completed_updates = state['coefficient'],state['completed_updates']
        if self.active:
            for name in ('predictor','target_isr','target_predictor','optimizer'):
                getattr(self,name).load_state_dict(state[name])


def instrument(original,helper):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    hits = [0,0,0]
    class Insert(ast.NodeTransformer):
        def visit_Assign(self,node):
            if isinstance(node.targets[0],ast.Name) and node.targets[0].id=='vae_loss':
                # Native Actor and Critic both assign vae_loss. Only change Actor.
                hits[2] += 1
                if hits[2] == 1:
                    return [node,*ast.parse('vae_loss = _isr.vae(vae_loss,prediction,mu,logvar,batch_target_prediction)').body]
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if ast.unparse(node)=='actor_loss.backward()':
                hits[0] += 1
                return ast.parse('actor_loss = _isr.add(actor_loss,policy_loss,pl_factor*vae_loss,cl_factor*a_cl_loss,mu,logvar)\nactor_loss.backward()').body
            if ast.unparse(node)=='network.actor_optimizer.step()':
                hits[1] += 1
                return [node,*ast.parse('_isr.step()').body]
            return self.generic_visit(node)
    tree = Insert().visit(tree)
    if hits != [1,1,2]:
        raise ValueError(f'Native update changed; hook count {hits}')
    scope = dict(original.__globals__,_isr=helper)
    exec(compile(ast.fix_missing_locations(tree),'<test-only traffic hooks>','exec'),scope)
    return scope[tree.body[0].name]
