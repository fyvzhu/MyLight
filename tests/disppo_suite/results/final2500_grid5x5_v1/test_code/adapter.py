"""Four independent, test-local DisPPO adaptations for a frozen long experiment."""
import ast
import inspect
import json
from pathlib import Path
import textwrap

METHODS = ('baseline','disppo','congestion_weighted','mean_consistency','adaptive_scale','cost_constrained')
CANDIDATES = METHODS[2:]


def attach(network):
    import torch
    from torch import nn
    critic = network.critic_network
    # All arms have the SAME dormant extra head/buffers, preserving native initialization RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(94173)
        critic.constraint_value = nn.Sequential(nn.LayerNorm(critic.hidden_dim*2),
            nn.Linear(critic.hidden_dim*2,128),nn.SiLU(),nn.Linear(128,1))
    for name,value in [('long_updates',0),('mean_coefficient',0.),('mean_calibrated',False),
                       ('scale_mean',0.),('scale_second',1.),('scale_std',1.),
                       ('scale_multiplier',1.),('scale_calibrated',False),('cost_dual',.1)]:
        dtype = torch.bool if type(value) is bool else torch.long if type(value) is int else torch.float64
        critic.register_buffer(name,torch.tensor(value,dtype=dtype))


def pool_state(sequence, num_meta):
    """State/GRU features BEFORE neighbor-action decoding: a state-only cost baseline."""
    import torch
    t,n,f = sequence.shape
    if n % num_meta:
        raise ValueError('Invalid Worker layout')
    x = sequence.reshape(t,num_meta,n//num_meta,f)
    return torch.cat((x.mean(2),(x.var(2,unbiased=False)+1e-6).sqrt()),-1)


def cost_returns_advantages(costs, values, budget, agents, seconds, gae_lambda=.95):
    """Undiscounted finite-episode average outstanding demand, relative to a fixed budget.

    The full final interval is observed; terminal value is zero, not a time-limit bootstrap.
    Native actor still updates only its original T-1 transitions.
    """
    import torch
    c = torch.as_tensor(costs,dtype=values.dtype,device=values.device).reshape(-1,1)
    if len(c)!=len(values) or values.shape[1:]!=(1,) or min(budget,agents,seconds)<=0:
        raise ValueError('Cost trajectory/value alignment mismatch')
    c = c/(budget*agents*seconds)
    returns = torch.flip(torch.cumsum(torch.flip(c,[0]),0),[0])
    advantages = torch.zeros_like(c)
    tail = torch.zeros_like(values[-1])
    next_value = torch.zeros_like(values[-1])
    for t in range(len(c)-1,-1,-1):
        tail = c[t]+next_value-values[t]+gae_lambda*tail
        advantages[t] = tail
        next_value = values[t]
    return advantages[:-1].detach(),returns[:-1].detach(),float(c.sum()-1.)


def install_runner(remote, experiment):
    import numpy as np
    import torch
    from long_trace import DemandTrace
    modified = remote.__ray_metadata__.modified_class
    base = modified.__ray_actor_class__
    if getattr(base,'_long2500_installed',False):
        return
    init,calculate = base.__init__,base.calculate_advantage_values
    def initialize(self,*args,**kwargs):
        init(self,*args,**kwargs)
        self.demand_trace = DemandTrace(self.env)
        self.demand_trace.install()
        original_reset,original_step = self.env.reset,self.env.step
        def reset(*a,**kw):
            self.congestion_observations=[]
            return original_reset(*a,**kw)
        def step(action):
            rows=[]
            for tls in self.env.tls_list:
                light=self.env.tls_dict[tls]
                q=sum(self.env.simulator.lane.getLastStepHaltingNumber(lane)
                      for lane in sorted(set(light.incoming_lane_list)))
                lanes=sorted(set(light.outgoing_lane_list))
                occupancy=np.mean([self.env.simulator.lane.getLastStepOccupancy(lane) for lane in lanes])/100. if lanes else 0.
                rows.append((q,occupancy))
            self.congestion_observations.append(rows)
            return original_step(action)
        self.env.reset,self.env.step=reset,step
    def targets(self):
        captured=[]
        hook=self.local_network.critic_network.gru.register_forward_hook(
            lambda module,inputs,output:captured.append((output[0]+inputs[0]).detach()))
        try:
            result=calculate(self)
        finally:
            hook.remove()
        if len(captured)!=1:
            raise ValueError('Expected one native full-sequence Critic replay')
        with torch.no_grad():
            value=self.local_network.critic_network.constraint_value(pool_state(captured[0],1)).squeeze(-1)
            adv,target,violation=cost_returns_advantages(self.demand_trace.costs,value,
                experiment['cost_budget_per_junction'],self.env.tls_all_agent_space,
                self.env.max_sumo_step,experiment['cost_gae_lambda'])
        n=self.return_buffers[0].shape[0]
        congestion=torch.tensor(self.congestion_observations[:-1],dtype=torch.float32)
        if congestion.shape!=(n,self.env.tls_all_agent_space,2) or adv.shape!=(n,1):
            raise ValueError('Native/cost/congestion trajectory misalignment')
        self.return_buffers.extend((congestion,adv,target,torch.full_like(adv,violation)))
        return result
    for cls in (base,modified):
        cls.__init__,cls.calculate_advantage_values=initialize,targets
    base._long2500_installed=True


def combine(original):
    import torch
    def merged(jobs):
        buffers,metrics=original(jobs)  # shuffles in-place; use resulting order for EVERY extra
        for index in (-4,-3,-2,-1):
            buffers.append(torch.cat([j[0][0][index] for j in jobs],1))
        return buffers,metrics
    return merged


def congestion_weights(observations, percentile=.8, high_weight=3.):
    import torch
    q,occupancy=observations.unbind(-1)
    threshold=torch.quantile(q.reshape(-1),percentile)
    severe=((q>=threshold)&(q>0))|(occupancy>=.75)
    weights=torch.where(severe,torch.full_like(q,high_weight),torch.ones_like(q))
    return weights/weights.mean()


def update_function(original, experiment, log_path):
    import torch
    from disppo import quantile_huber_loss
    from parameters import NETWORK_PARAMS as P, TRAIN_PARAMS
    method=experiment['method']
    if method not in METHODS:
        raise ValueError('Unknown long-test method')
    # Keep the native Actor, GAE, VAE and contrastive code. Replace three audited AST nodes only.
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    hits={'value':0,'actor':0,'critic':0}
    class Hooks(ast.NodeTransformer):
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='value_loss':
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='quantile_huber_loss':
                    hits['value']+=1
                    return ast.parse('value_loss = _long_value(values, batch_target_values, experience_buffers[10].to(device))').body[0]
            return self.generic_visit(node)
        def visit_Expr(self,node):
            call=node.value
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='backward' and isinstance(call.func.value,ast.Name):
                name=call.func.value.id
                if name=='actor_loss':
                    hits['actor']+=1
                    return ast.parse('actor_loss = actor_loss + _long_actor(imp_weights)\nactor_loss.backward()').body
                if name=='critic_loss':
                    hits['critic']+=1
                    return ast.parse('critic_loss = _long_critic(critic_loss, values, batch_target_values)\ncritic_loss.backward()').body
            return self.generic_visit(node)
    tree=Hooks().visit(tree)
    if hits!={'value':1,'actor':1,'critic':1}:
        raise ValueError('Native PPO AST changed; review before long training')
    scope=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree),'<long2500 test hooks>','exec'),scope)
    native=scope[tree.body[0].name]

    def update(network,device,experience_buffers,**kwargs):
        critic=network.critic_network
        if method!='baseline' and network.ppo_variant!='disppo':
            raise ValueError('All candidates require complete DisPPO')
        congestion,cost_adv,cost_target,violation=[x.to(device) for x in experience_buffers[-4:]]
        meta=1 if P.CO_TRAIN else TRAIN_PARAMS.NUM_META_AGENTS
        t,n=experience_buffers[0].shape[:2]
        if cost_adv.shape!=(t,meta) or n%meta:
            raise ValueError('Cost buffers must remain separated by Worker')
        weights=congestion_weights(congestion,experiment['congestion_percentile'],experiment['congestion_weight'])
        shared=[p for name,p in critic.named_parameters() if p.requires_grad and not name.startswith('constraint_value.')]
        features=[];rows=[];actor_rows=[];epoch=[0]
        hook=critic.gru.register_forward_hook(lambda module,inputs,out:features.append(out[0]+inputs[0]))
        def norm(loss):
            gradients=torch.autograd.grad(loss,shared,allow_unused=True,retain_graph=True)
            return torch.stack([g.detach().square().sum() for g in gradients if g is not None]).sum().sqrt()
        if method=='adaptive_scale':
            y=experience_buffers[9].detach().double().to(device)
            with torch.no_grad():
                mean,second=y.mean(),y.square().mean()
                decay=0. if int(critic.long_updates)==0 else experiment['scale_decay']
                critic.scale_mean.mul_(decay).add_(mean*(1-decay))
                critic.scale_second.mul_(decay).add_(second*(1-decay))
                critic.scale_std.copy_((critic.scale_second-critic.scale_mean.square()).clamp(min=experiment['scale_floor']**2).sqrt().clamp(max=experiment['scale_ceiling']))
        def qr(q,y,old,kappa=None):
            return quantile_huber_loss(q,y,old,kappa=network.disppo_config['huber_kappa'] if kappa is None else kappa,
                                      value_clip=network.disppo_config['value_clip'])
        def value(q,y,old):
            if method=='congestion_weighted':
                delta=y.detach().unsqueeze(-2)-q.unsqueeze(-1)
                k=network.disppo_config['huber_kappa']
                tau=(torch.arange(q.shape[-1],device=device,dtype=q.dtype)+.5)/q.shape[-1]
                huber=torch.where(delta.abs()<=k,.5*delta.square(),k*(delta.abs()-.5*k))
                loss=.5*((tau.reshape(1,1,-1,1)-(delta.detach()<0).to(q.dtype)).abs()*huber).mean((-1,-2))
                return (weights*loss).mean()
            if method=='adaptive_scale':
                std=critic.scale_std.to(q.dtype)
                normalized=quantile_huber_loss(q/std,y/std,old/std,kappa=1.,value_clip=None)
                if not bool(critic.scale_calibrated):
                    a,b=norm(qr(q,y,old)),norm(normalized)
                    if min(float(a),float(b))<=1e-12:
                        raise ValueError('Zero gradients in normalization calibration')
                    critic.scale_multiplier.fill_(min(100.,max(.001,float(a/b))))
                    critic.scale_calibrated.fill_(True)
                return critic.scale_multiplier.to(q.dtype)*normalized
            return qr(q,y,old)
        def actor(ratio):
            if method!='cost_constrained':
                return ratio.new_zeros(())
            a=cost_adv.detach().repeat_interleave(n//meta,dim=1)
            # Upper cost surrogate is pessimistic; reward surrogate is unchanged native PPO.
            loss=torch.maximum(ratio*a,ratio.clamp(1-P.EPS_CLIP,1+P.EPS_CLIP)*a).mean()
            actor_rows.append(float(loss.detach()))
            return critic.cost_dual.to(ratio.dtype).detach()*loss
        def extra(loss,q,y):
            f=features.pop()
            row={}
            if method=='mean_consistency':
                mse=(q.mean(-1)-y.detach().mean(-1)).square().mean()
                if not bool(critic.mean_calibrated):
                    a,b=norm(P.VL_FACTOR*qr(q,y,experience_buffers[10].to(device))),norm(mse)
                    if min(float(a),float(b))<=1e-12:
                        raise ValueError('Zero gradients in mean consistency calibration')
                    critic.mean_coefficient.fill_(min(1.,max(1e-8,experiment['mean_gradient_ratio']*float(a/b))))
                    critic.mean_calibrated.fill_(True)
                loss=loss+critic.mean_coefficient.to(q.dtype)*mse
                row['mean_consistency_mse']=float(mse.detach())
            if method=='cost_constrained':
                predicted=critic.constraint_value(pool_state(f,meta)).squeeze(-1)
                mse=(predicted-cost_target.detach()).square().mean()
                loss=loss+experiment['cost_value_coefficient']*mse
                row['cost_value_mse']=float(mse.detach())
            rows.append(row)
            epoch[0]+=1
            return loss
        scope.update(_long_value=value,_long_actor=actor,_long_critic=extra)
        try:
            result=native(network,device,experience_buffers,**kwargs)
        finally:
            hook.remove()
            for key in ('_long_value','_long_actor','_long_critic'):
                scope.pop(key,None)
        if epoch[0]!=P.K_EPOCH or not all(torch.isfinite(torch.as_tensor(x)) for x in result):
            raise FloatingPointError('Nonfinite update or missing Critic hook')
        if method=='cost_constrained':
            # Full undiscounted finite-episode normalized cost, ONE equal-weight sample/Worker.
            with torch.no_grad():
                critic.cost_dual.add_(experiment['dual_learning_rate']*violation[0].mean()).clamp_(0,experiment['dual_max'])
        critic.long_updates.add_(1)
        row={'completed_updates':int(critic.long_updates),'method':method,
             'congestion_weight_max':float(weights.max()),'congestion_weight_mean':float(weights.mean()),
             'mean_coefficient':float(critic.mean_coefficient),'return_scale':float(critic.scale_std),
             'normalization_loss_multiplier':float(critic.scale_multiplier),
             'dual':float(critic.cost_dual),'mean_relative_cost_violation':float(violation[0].mean()),
             'cost_actor_surrogate':sum(actor_rows)/len(actor_rows) if actor_rows else None}
        for key in set().union(*(r.keys() for r in rows)):
            row[key]=sum(r[key] for r in rows)/len(rows)
        with Path(log_path).open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        print(f'[Mechanism] update={row["completed_updates"]} method={method} mean_coef={row["mean_coefficient"]:.6g} scale={row["return_scale"]:.4g} dual={row["dual"]:.5g}',flush=True)
        return result
    return update
