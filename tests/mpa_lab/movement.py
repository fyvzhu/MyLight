"""Phase-to-movement residuals; only current observations and static topology."""
from collections import Counter
import math
import torch
from torch import nn
from diagnostics import summarize_attention,policy_probe


def compare_reference(actual,reference):
    """Keep decisions/data exact; permit FP roundoff only in derived logp/GAE."""
    import numpy as np
    exact={};maximum={};accepted={}
    for j in range(10):
        key=f'buffer_{j}';a=actual[key];b=reference[key]
        same=a.shape==b.shape
        exact[key]=bool(same and np.array_equal(a,b))
        accepted[key]=exact[key]
        if j in (2,8,9):
            maximum[key]=float(np.max(np.abs(a-b))) if same else None
            accepted[key]=bool(same and np.isfinite(a).all() and np.isfinite(b).all()
                               and np.allclose(a,b,atol=1e-6,rtol=1e-6))
    if not all(accepted.values()):raise ValueError('Initial native rollout differs from reference: '+str(accepted))
    return dict(exact=exact,accepted=accepted,derived_max_abs_error=maximum,derived_atol=1e-6,derived_rtol=1e-6)


def topology(env):
    """Padding is structural; zero-demand movements remain valid."""
    width=env.tls_obs_space[0];valid=[];multiplicity=[]
    for tls in env.tls_list:
        pairs=env.tls_dict[tls].traffic_movement_list
        count=Counter(il for il,ol in pairs)
        if not pairs or len(pairs)>width:raise ValueError('Invalid movement topology')
        valid.append([True]*len(pairs)+[False]*(width-len(pairs)))
        multiplicity.append([count[il] for il,ol in pairs]+[1]*(width-len(pairs)))
    return torch.tensor(valid),torch.tensor(multiplicity,dtype=torch.float32)


class MovementResidual(nn.Module):
    def __init__(self,mode,valid,multiplicity,cfg,original_width=256):
        super().__init__()
        if mode not in ('phase_pool','movement_attn','mpa'):raise ValueError(mode)
        d=cfg['dim'];self.heads=cfg['heads'];self.dim=d;self.mode=mode
        if d%self.heads:raise ValueError('dim must be divisible by heads')
        self.bound=cfg['residual_bound'];self.pool_weights=cfg['pool_weights']
        self.register_buffer('valid',valid.bool(),persistent=False)
        self.register_buffer('multiplicity',multiplicity.float(),persistent=False)
        self.encoder=nn.Sequential(nn.Linear(8,d),nn.SiLU(),nn.Linear(d,d))
        self.query=nn.Linear(original_width*2,d)
        self.key=nn.Linear(d,d);self.value=nn.Linear(d,d)
        self.mix=nn.Linear(d,d);self.output=nn.Linear(d,original_width)
        # One zero initialization only: output learns first, then Q/K/encoder.
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        if mode=='mpa':self.relation_bias=nn.Parameter(torch.zeros(self.heads,3))
        self.context=None;self.record=False;self.last_weights=None;self.stats={}
        self.diagnose=False;self.probe=None;self.last_capture=None
        self.probe_limit=128;self.occupancy_threshold=.8

    def forward(self,raw,phase,phase_embedding,memory,phase_mask):
        self.probe=None
        rows,p,m=phase.shape
        if raw.shape!=(rows,m,8) or rows%self.valid.shape[0]:raise ValueError('Movement/time/Worker alignment')
        valid=self.valid.repeat(rows//self.valid.shape[0],1)
        counts=self.multiplicity.repeat(rows//self.valid.shape[0],1)
        if valid.shape!=(rows,m) or memory.shape[1]!=1:raise ValueError('Static topology mismatch')
        legal=~phase_mask.bool()
        if not legal.any(-1).all() or not valid.any(-1).all():raise ValueError('No valid phase/movement')
        observed=phase.masked_select(valid[:,None,:].expand_as(phase))
        if not ((observed==0)|(observed==.5)|(observed==1)).all():raise ValueError('Expected r/g/G encoding')
        relation=torch.where(phase==1,0,torch.where(phase==.5,1,2)).long()
        # Explicitly remove padding before encoding, including adversarial filler.
        token=self.encoder(raw.masked_fill(~valid[...,None],0))
        q=self.query(torch.cat([phase_embedding,memory.expand(-1,p,-1)],-1))
        k=self.key(token);v=self.value(token)
        dh=self.dim//self.heads
        qh=q.reshape(rows,p,self.heads,dh).transpose(1,2)
        kh=k.reshape(rows,m,self.heads,dh).transpose(1,2)
        vh=v.reshape(rows,m,self.heads,dh).transpose(1,2)
        scores=None
        if self.mode=='phase_pool':
            fixed=phase.new_tensor(self.pool_weights)[relation]/counts[:,None,:]
            fixed=fixed.masked_fill(~valid[:,None,:],0)
            weights=(fixed/fixed.sum(-1,keepdim=True))[:,None].expand(-1,self.heads,-1,-1)
            # Use Q,K,V in both controls, matching learned parameter counts.
            content=(kh+vh)/math.sqrt(2)
        else:
            scores=(qh@kh.transpose(-1,-2))/math.sqrt(dh)
            scores=scores-counts.log()[:,None,None,:]
            if self.mode=='mpa':
                bias=self.relation_bias[:,relation].permute(1,0,2,3)
                scores=scores+bias
            weights=scores.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
            content=vh
        # Never run softmax on an all-masked phase row; mask invalid outputs afterwards.
        weights=weights*legal[:,None,:,None]
        attended=(weights@content).transpose(1,2).reshape(rows,p,self.dim)
        delta=self.bound*torch.tanh(self.output(torch.nn.functional.silu(self.mix(attended+q))))
        delta=delta*legal[...,None]
        self.last_weights=weights.detach().mean(1).cpu() if self.record else None
        with torch.no_grad():
            attention=weights.detach();den=(legal.sum()*self.heads).clamp_min(1)
            entropy=-(attention*attention.clamp_min(1e-12).log()).sum()/den
            self.stats=dict(attention_entropy=float(entropy),
                residual_rms=float(delta.detach().square().mean().sqrt()),
                padding_attention_mass=float((attention*(~valid[:,None,None,:])).sum()/den))
            for j,label in enumerate(('protected','permissive','red')):
                self.stats['attention_mass_'+label]=float((attention*(relation[:,None]==j)).sum()/den)
            if self.mode=='mpa':
                for j,label in enumerate(('protected','permissive','red')):
                    self.stats['relation_bias_'+label]=float(self.relation_bias[:,j].mean())
                self.stats['relation_bias_protected_minus_red']=float((self.relation_bias[:,0]-self.relation_bias[:,2]).mean())
                self.stats['relation_bias_permissive_minus_red']=float((self.relation_bias[:,1]-self.relation_bias[:,2]).mean())
        if self.diagnose or self.record:
            summarize_attention(self,weights,content,q,delta,relation,valid,counts,legal,raw,scores)
        return delta


def attach_actor(model,mode,valid,multiplicity,cfg):
    actor=model.actor_network
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(cfg['initialization_seed']).get_state())
        actor.mpa=MovementResidual(mode,valid,multiplicity,cfg,actor.hidden_dim)
    def capture(module,args):
        raw,phase,attrs,mask=args[:4];m=module.input_dim[0]
        actor.mpa.last_capture=None
        actor.mpa.context=(raw.reshape(-1,m,8),phase.reshape(-1,phase.shape[-2],m),mask.reshape(-1,mask.shape[-1]))
    def fuse(module,args,output):
        branch=actor.mpa;raw,phase,mask=branch.context
        branch.context=None
        delta=branch(raw,phase,args[0],args[1],mask)
        if branch.probe is not None:branch.probe['base']=output[branch.probe['rows']].detach()
        branch.stats['residual_relative_norm']=float(delta.detach().norm()/output.detach().norm().clamp_min(1e-12))
        return output+delta
    actor.register_forward_pre_hook(capture)
    actor.decoder.register_forward_hook(fuse)
    actor.policy_layer.register_forward_hook(lambda module,args,out:policy_probe(actor.mpa,module,args,out))
    model.actor_optimizer.add_param_group({'params':actor.mpa.parameters(),'lr':model.actor_lr})
