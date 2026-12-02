"""Small overridable method interface. Native reward PPO remains in driver_unicorn."""
import numpy as np
import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, output):
        super().__init__(); self.context = None
        self.net = nn.Sequential(nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, output))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)


class Inject:
    def __init__(self, head): self.head = head
    def __call__(self, module, args):
        f = self.head.context; x = args[0]
        if f is None: raise RuntimeError('Critic residual requires aligned causal traffic context')
        if f.numel()//40 != x.numel()//x.shape[-1]: raise ValueError('Traffic/Worker/time/phase alignment failed')
        f = f.reshape(*x.shape[:-1], 40).to(x.device, x.dtype)
        return (x+self.head.net(f), *args[1:])


class BaseMethod:
    SPEC = dict(name='disppo', mechanism='Native complete DisPPO control')
    feature = None        # 0 receiving current, 1 propagation-aligned histories
    current_only = False
    cost = None           # 0 overdue waiting; 1 outstanding demand; 2 empirical excess
    coefficient = 0.
    switching = False

    def attach(self, model):
        # Private CPU initialization leaves all native weights and CPU/CUDA RNGs intact.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(9019).get_state())
            if self.feature is not None:
                c = model.critic_network
                c.lab_residual = Residual(c.value_layer[0].in_features)
                c.value_layer[0].register_forward_pre_hook(Inject(c.lab_residual))
                model.critic_optimizer.add_param_group({'params': c.lab_residual.parameters(), 'lr': model.critic_lr})
            if self.cost is not None:
                model.lab_cost = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))
                nn.init.zeros_(model.lab_cost[-1].weight); nn.init.zeros_(model.lab_cost[-1].bias)
                model.register_buffer('lab_threshold', torch.tensor(.8))
                model.lab_cost_optimizer = torch.optim.Adam(model.lab_cost.parameters(), lr=model.critic_lr)

    def set_context(self, model, features):
        if self.feature is None: return
        f = features[:, self.feature]
        if self.current_only:
            f = torch.cat([f[..., :8], torch.zeros_like(f[..., 8:])], -1)
        model.critic_network.lab_residual.context = f

    def clear(self, model):
        if self.feature is not None: model.critic_network.lab_residual.context = None

    def prepare(self, model, extra, window):
        self.extra = extra; self.stats = {}; self.advantages = None
        if self.cost is None: return
        costs = extra['costs'][..., 0 if self.cost == 0 else 1]
        states = extra['state']; length, agents = costs.shape
        advantage = torch.zeros_like(costs); mask = torch.zeros_like(costs)
        starts = list(range(0, length-window+1, window))
        if not starts: raise ValueError('Rollout too short for complete cost windows')
        inputs = torch.cat([states[t] for t in starts], 0)
        observed = torch.cat([costs[t:t+window].mean(0) for t in starts], 0)
        target = observed
        if self.cost == 2:
            target = torch.relu(observed-model.lab_threshold.detach())/.2
            self.stats['old_empirical_threshold'] = float(model.lab_threshold)
            self.stats['tail_exceedance_rate'] = float((observed>model.lab_threshold).float().mean())
        with torch.no_grad(): baseline = model.lab_cost(inputs).squeeze(-1)
        delta = (target-baseline).reshape(len(starts), agents)
        for j, t in enumerate(starts):
            advantage[t:t+window] = delta[j]; mask[t:t+window] = 1
        self.advantages = advantage.detach(); self.valid = mask
        self.fit_inputs = inputs.detach(); self.fit_target = target.detach(); self.observed = observed.detach()
        self.stats.update(cost_target_mean=float(target.mean()), cost_baseline_MAE=float((target-baseline).abs().mean()),
                          valid_cost_transitions=int(mask.sum()), dropped_tail_steps=length-len(starts)*window)

    def actor_loss(self, model, policy, ratio):
        if self.switching:
            # extra previous phase flags come from before the current sampled action.
            previous = self.extra['features'][:, 0, ..., 6].to(policy.device)
            known = previous.sum(-1)>0
            switch_probability = 1-(policy*previous).sum(-1)
            loss = (switch_probability*known).sum()/known.sum().clamp_min(1)*(5./15.)
        elif self.cost is not None:
            a = self.advantages.to(ratio.device); mask = self.valid.to(ratio.device)
            from parameters import NETWORK_PARAMS
            clipped = ratio.clamp(1-NETWORK_PARAMS.EPS_CLIP, 1+NETWORK_PARAMS.EPS_CLIP)
            loss = (torch.maximum(ratio*a, clipped*a)*mask).sum()/mask.sum().clamp_min(1)
        else: return None
        self.stats['actor_extra_unweighted'] = float(loss.detach())
        self.stats['actor_extra_weighted'] = float(loss.detach())*self.coefficient
        self.stats['ratio_mean'] = float(ratio.detach().mean())
        self.stats['approx_policy_KL'] = float((-ratio.detach().clamp_min(1e-12).log()).mean())
        return self.coefficient*loss

    def after_update(self, model):
        if self.feature is not None:
            params = list(model.critic_network.lab_residual.parameters())
            self.stats['traffic_residual_gradient_norm'] = float(sum(
                p.grad.detach().square().sum() for p in params if p.grad is not None).sqrt())
        if self.cost is None: return
        from parameters import NETWORK_PARAMS
        for _ in range(NETWORK_PARAMS.K_EPOCH):
            model.lab_cost_optimizer.zero_grad()
            prediction = model.lab_cost(self.fit_inputs).squeeze(-1)
            loss = torch.nn.functional.smooth_l1_loss(prediction, self.fit_target)
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.lab_cost.parameters(), 1.)
            model.lab_cost_optimizer.step()
        self.stats.update(independent_cost_fit_loss=float(loss.detach()), cost_head_gradient_norm=float(norm))
        if self.cost == 2:
            # Frozen throughout PPO, updated only using this batch's real outcomes afterwards.
            with torch.no_grad(): model.lab_threshold.mul_(.95).add_(torch.quantile(self.observed, .8)*.05)
        self.advantages = None; self.fit_inputs = self.fit_target = self.observed = None

    def extra_state(self, model):
        return {} if self.cost is None else {'cost_optimizer': model.lab_cost_optimizer.state_dict()}

    def restore_extra(self, model, state):
        if self.cost is not None: model.lab_cost_optimizer.load_state_dict(state['cost_optimizer'])
