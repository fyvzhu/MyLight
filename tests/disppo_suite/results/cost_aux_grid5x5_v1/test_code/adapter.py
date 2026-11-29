"""Test-only congestion-cost supervision. No production module imports this file."""
import ast
import inspect
import json
import textwrap
from pathlib import Path

VERSION = 'disppo_cost_aux_v1'


def attach_head(network):
    """Identical dormant heads in every arm; preserve the original RNG stream."""
    import torch
    from torch import nn
    critic = network.critic_network
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81473)
        critic.cost_head = nn.Sequential(nn.LayerNorm(critic.hidden_dim * 4),
            nn.Linear(critic.hidden_dim * 4, 128), nn.SiLU(), nn.Linear(128, 2))
    critic.register_buffer('cost_coefficient', torch.tensor(0., dtype=torch.float64))
    critic.register_buffer('cost_calibrated', torch.tensor(False))
    critic.register_buffer('cost_updates', torch.tensor(0, dtype=torch.long))


def future_targets(interval_cost, interval_seconds, agents, horizons):
    """Full observed windows only; never label a truncated suffix as congestion-free."""
    import numpy as np
    cost = np.asarray(interval_cost, dtype=float)
    if cost.ndim != 1 or not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError('Invalid per-second unfinished-demand integral')
    if interval_seconds <= 0 or agents <= 0:
        raise ValueError('Invalid interval or junction count')
    size = len(cost) - 1  # Native PPO deliberately excludes the final stored action.
    if size < 1:
        raise ValueError('A full trajectory is required')
    labels = np.zeros((size, 1, len(horizons)), dtype=np.float32)
    valid = np.zeros_like(labels, dtype=bool)
    prefix = np.r_[0., np.cumsum(cost)]
    for j, h in enumerate(horizons):
        if type(h) is not int or h <= 0:
            raise ValueError('Positive integer prediction horizons required')
        n = min(size, max(0, len(cost) - h + 1))
        t = np.arange(n)
        mean_per_junction = (prefix[t+h] - prefix[t]) / (interval_seconds*h*agents)
        labels[:n, 0, j] = np.log1p(mean_per_junction)
        valid[:n, 0, j] = True
    return labels, valid


class DemandTrace:
    """Passive training labels: departed - arrived + pending, counted each second."""
    def __init__(self, env):
        self.env = env
        self.reset_original, self.second_original, self.step_original = env.reset, env.step_a_sumo_step, env.step
        self.clear()

    def clear(self):
        self.departed = self.arrived = 0
        self.integral = 0.
        self.costs = []
        self.last_second = None

    def reset(self, *args, **kwargs):
        self.clear()
        result = self.reset_original(*args, **kwargs)
        self.integral = 0.
        return result

    def second(self):
        result = self.second_original()
        sim = self.env.simulator.simulation
        now = float(sim.getTime())
        if self.last_second is not None and abs(now-self.last_second-1.) > 1e-6:
            raise ValueError('Cost trace requires consecutive one-second simulator steps')
        self.last_second = now
        self.departed += int(sim.getDepartedNumber())
        self.arrived += int(sim.getArrivedNumber())
        pending = len(sim.getPendingVehicles())
        outstanding = self.departed - self.arrived + pending
        if outstanding < 0:
            raise ValueError('Invalid unfinished-demand counter')
        self.integral += outstanding
        return result

    def step(self, *args, **kwargs):
        self.integral = 0.
        before = self.env.sumo_step
        result = self.step_original(*args, **kwargs)
        # Native check_terminal closes SUMO before step() returns.
        elapsed = self.env.sumo_step-before
        if abs(elapsed-self.env.sumo_steps_green_phase) > 1e-6:
            raise ValueError('Unexpected truncated decision interval')
        self.costs.append(self.integral)
        return result

    def install(self):
        self.env.reset, self.env.step_a_sumo_step, self.env.step = self.reset, self.second, self.step

    def remove(self):
        self.env.reset, self.env.step_a_sumo_step, self.env.step = self.reset_original, self.second_original, self.step_original


def install_runner(remote, experiment):
    """Append two named-in-contract tensors, leaving all native buffer slots intact."""
    import torch
    modified = remote.__ray_metadata__.modified_class
    base = modified.__ray_actor_class__
    if getattr(base, '_cost_labels_installed', False):
        return
    original_init, original_calculate = base.__init__, base.calculate_advantage_values

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.cost_trace = DemandTrace(self.env)
        self.cost_trace.install()

    def calculate(self):
        result = original_calculate(self)
        target, valid = future_targets(self.cost_trace.costs, self.env.sumo_steps_green_phase,
                                      self.env.tls_all_agent_space, experiment['cost_horizons'])
        if target.shape[0] != self.return_buffers[0].shape[0]:
            raise ValueError('Cost labels are not aligned with native transition buffers')
        self.return_buffers.extend((torch.from_numpy(target), torch.from_numpy(valid)))
        return result

    for cls in (base, modified):
        cls.__init__, cls.calculate_advantage_values = init, calculate
    base._cost_labels_installed = True


def combine_with_cost(original):
    """Native combine shuffles jobs in place; append targets in that SAME order."""
    import torch
    def combine(jobs):
        result, metrics = original(jobs)
        for slot in (-2, -1):
            result.append(torch.cat([job[0][0][slot] for job in jobs], dim=1))
        return result, metrics
    return combine


def pooled_features(phase_features, mask, num_meta):
    """Training-only network mean/std, separately pooled inside each Worker."""
    import torch
    t, total_agents, phases = mask.shape
    if total_agents % num_meta:
        raise ValueError('Worker/junction feature layout mismatch')
    f = phase_features.reshape(t, total_agents, phases, -1)
    legal = (~mask.bool()).unsqueeze(-1)
    count = legal.sum(-2)
    if (count == 0).any():
        raise ValueError('No legal phase')
    per_node = (f * legal).sum(-2) / count
    grouped = per_node.reshape(t, num_meta, total_agents//num_meta, -1)
    mean = grouped.mean(2)
    # Smooth, finite derivative at spatially constant features.
    std = (grouped.var(2, unbiased=False) + 1e-6).sqrt()
    return torch.cat((mean, std), -1)


def cost_update(original, experiment, log_path):
    """Add one auxiliary loss at native Critic backward; Actor/QR/GAE unchanged."""
    if experiment['method'] != 'disppo_cost_aux':
        return original
    import torch
    from parameters import NETWORK_PARAMS as P, TRAIN_PARAMS
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    hits = []
    class Add(ast.NodeTransformer):
        def visit_Expr(self, node):
            call = node.value
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == 'backward' and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == 'critic_loss'):
                hits.append(node)
                return ast.parse('critic_loss = _cost_add(critic_loss, value_loss)\ncritic_loss.backward()').body
            return self.generic_visit(node)
    tree = Add().visit(tree)
    if len(hits) != 1:
        raise ValueError('Review native PPO Critic backward before running this experiment')
    scope = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<test-only cost auxiliary>', 'exec'), scope)
    native = scope[tree.body[0].name]

    def update(network, device, experience_buffers, **kwargs):
        if network.ppo_variant != 'disppo':
            raise ValueError('The candidate requires the COMPLETE DisPPO')
        critic = network.critic_network
        target, valid = [b.to(device) for b in experience_buffers[-2:]]
        mask = experience_buffers[3].to(device)
        num_meta = 1 if P.CO_TRAIN else TRAIN_PARAMS.NUM_META_AGENTS
        if target.shape != (mask.shape[0], num_meta, 2) or valid.dtype != torch.bool or not valid.any():
            raise ValueError('No complete, aligned future cost windows')
        features, rows = [], []
        hook = critic.value_layer[1].register_forward_hook(lambda module, inputs, out: features.append(out))
        shared = [p for name, p in critic.named_parameters()
                  if p.requires_grad and not name.startswith(('cost_head.', 'quantile_head.'))]

        def vector(loss):
            gradients = torch.autograd.grad(loss, shared, allow_unused=True, retain_graph=True)
            return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                              for p, g in zip(shared, gradients)])

        def add(critic_loss, value_loss):
            f = pooled_features(features.pop(), mask, num_meta)
            prediction = critic.cost_head(f)
            aux = (prediction[valid] - target.detach()[valid]).square().mean()
            if not torch.isfinite(aux):
                raise FloatingPointError('Nonfinite cost auxiliary loss')
            diagnostic = {}
            if not rows:
                gv, ga = vector(P.VL_FACTOR*value_loss), vector(aux)
                vn, an = float(gv.norm()), float(ga.norm())
                if not critic.cost_calibrated.item():
                    if min(vn, an) <= 1e-12:
                        raise ValueError('Cannot calibrate auxiliary coefficient from zero gradients')
                    coefficient = min(1., max(1e-8, experiment['initial_gradient_ratio'] * vn/an))
                    critic.cost_coefficient.fill_(coefficient)
                    critic.cost_calibrated.fill_(True)
                    print(f'[Cost calibration] coefficient={coefficient:.8g}; shared gradient ratio target={experiment["initial_gradient_ratio"]}', flush=True)
                diagnostic = {'weighted_cost_to_value_gradient_ratio': float(critic.cost_coefficient)*an/vn if vn else None,
                    'value_cost_gradient_cosine': float(gv@ga)/(vn*an) if vn*an else None,
                    'value_gradient_norm': vn, 'unweighted_cost_gradient_norm': an}
            coefficient = float(critic.cost_coefficient)
            rows.append({'cost_mse_log1p':float(aux.detach()), 'coefficient':coefficient,
                         'weighted_cost_loss':coefficient*float(aux.detach()), **diagnostic})
            return critic_loss + coefficient*aux

        scope['_cost_add'] = add
        try:
            result = native(network, device, experience_buffers, **kwargs)
        finally:
            hook.remove()
            scope.pop('_cost_add', None)
        if len(rows) != P.K_EPOCH:
            raise ValueError('Auxiliary loss did not execute exactly once per Critic epoch')
        log_path_ = Path(log_path)
        critic.cost_updates.add_(1)
        row = {'completed_updates':int(critic.cost_updates), **rows[0],
               'cost_mse_log1p':sum(r['cost_mse_log1p'] for r in rows)/len(rows),
               'valid_windows_per_horizon':valid.sum((0,1)).tolist(), 'critic_epochs':len(rows)}
        with log_path_.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        print(f'[Cost auxiliary] update={row["completed_updates"]} loss={row["cost_mse_log1p"]:.5f} coefficient={row["coefficient"]:.8g} gradient_ratio={row["weighted_cost_to_value_gradient_ratio"]:.4g}', flush=True)
        return result
    return update


def trim_log(path, completed):
    """Discard diagnostics from work beyond the last complete optimizer checkpoint."""
    path = Path(path)
    if path.exists():
        rows = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row['completed_updates'] <= completed:
                rows.append(json.dumps(row, allow_nan=False)+'\n')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(''.join(rows))
        temporary.replace(path)
