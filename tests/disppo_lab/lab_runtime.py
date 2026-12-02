"""Test-only hooks around the frozen official model, Runner and PPO function."""
import ast
import inspect
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from lab_plugin import Method
from lab_resources import lease
from lab_traffic import Traffic

METHOD = Method()
MODEL = None
PASSIVE = os.environ.get('UNICORN_LAB_PASSIVE', '1') == '1'
CASE = Path(os.environ['UNICORN_LAB_CASE']) if 'UNICORN_LAB_CASE' in os.environ else None


def install_model(cls):
    original = cls.__init__
    def init(self, *args, **kwargs):
        global MODEL
        original(self, *args, **kwargs); METHOD.attach(self)
        if MODEL is None: MODEL = self
    cls.__init__ = init


def install_runner(remote):
    base = remote.__ray_metadata__.modified_class.__ray_actor_class__
    modified = remote.__ray_metadata__.modified_class
    original_episode = base.run_episode_single_threaded
    original_calculate = base.calculate_advantage_values
    original_job = base.job
    def episode(self):
        detail = self.id == 0 and (self.curr_episode == 1 or self.curr_episode % 100 == 0)
        traffic = Traffic(self.env, detail=detail)
        self.lab_traffic = traffic
        if not PASSIVE and METHOD.feature is None and METHOD.cost is None and not METHOD.switching:
            return original_episode(self)
        def before(module, args):
            phase = args[1].detach().cpu().numpy()
            if phase.ndim == 4: phase = phase[0]
            traffic.capture(phase)
        def after(module, args, output):
            if detail:
                traffic.policies.append(output[0].detach().cpu().numpy().reshape(len(self.env.tls_list), -1))
                traffic.latents.append([output[j].detach().cpu().numpy() for j in (3, 4)])
        first = self.local_network.register_forward_pre_hook(before)
        second = self.local_network.register_forward_hook(after)
        step = self.env.step; second_step = self.env.step_a_sumo_step
        def advance():
            result = second_step(); traffic.second(); return result
        def action(a):
            result = step(a); traffic.after_action(a, result); return result
        self.env.step = action; self.env.step_a_sumo_step = advance
        try: return original_episode(self)
        finally:
            first.remove(); second.remove(); self.env.step = step; self.env.step_a_sumo_step = second_step
            METHOD.clear(self.local_network)
    def calculate(self):
        tr = self.lab_traffic
        if tr.rows:
            features = torch.as_tensor(np.asarray(tr.rows))
            if len(features) != len(self.experience_buffers[0]): raise ValueError('Trace/rollout mismatch')
            METHOD.set_context(self.local_network, features)
        try: result = original_calculate(self)
        finally: METHOD.clear(self.local_network)
        if tr.detail and tr.rows:
            folder = CASE/'traces'; folder.mkdir(exist_ok=True)
            arrays = tr.arrays()
            arrays.update({f'buffer_{j}': b.detach().cpu().numpy() for j, b in enumerate(self.return_buffers)})
            arrays['vae_mu_logvar'] = np.asarray(tr.latents)
            np.savez_compressed(folder/f'update_{self.curr_episode:08d}_worker_{self.id}.npz', **arrays)
        return result
    def job(self, number):
        results, metrics, info = original_job(self, number)
        tr = self.lab_traffic
        if tr.rows:
            info['lab_summary'] = tr.summary()
            # Preserve the 10/11 native buffer indices and actual shuffled Worker order.
            info['lab_extra'] = dict(features=torch.as_tensor(np.asarray(tr.rows[:-1])),
                                     state=torch.as_tensor(np.asarray(tr.states[:-1])),
                                     costs=torch.as_tensor(np.asarray(tr.costs[1:])))
        return results, metrics, info
    for cls in (base, modified):
        cls.run_episode_single_threaded = episode; cls.calculate_advantage_values = calculate; cls.job = job


def modified_ppo(native):
    tree = ast.parse(inspect.getsource(native))
    class AddLoss(ast.NodeTransformer):
        count = 0
        def visit_Expr(self, node):
            if ast.unparse(node).strip() == 'actor_loss.backward()':
                self.count += 1
                return [*ast.parse('actor_loss = lab_add_actor_loss(network, policy, imp_weights, actor_loss)').body, node]
            return node
    change = AddLoss(); tree = change.visit(tree)
    if change.count != 1: raise ValueError('Review native Actor update insertion point')
    scope = dict(native.__globals__)
    def add(model, policy, ratio, loss):
        METHOD.stats.update(ratio_mean=float(ratio.detach().mean()),
                            approx_policy_KL=float((-ratio.detach().clamp_min(1e-12).log()).mean()))
        extra = METHOD.actor_loss(model, policy, ratio)
        if extra is None: return loss
        # Measure scale before the common native clipping. Retains this same graph.
        gradients = torch.autograd.grad(extra, list(model.actor_network.parameters()), retain_graph=True, allow_unused=True)
        METHOD.stats['actor_extra_gradient_norm'] = float(sum(
            g.detach().square().sum() for g in gradients if g is not None).sqrt())
        return loss+extra
    scope['lab_add_actor_loss'] = add
    exec(compile(ast.fix_missing_locations(tree), native.__code__.co_filename, 'exec'), scope)
    return scope[native.__name__]


class Update:
    def __init__(self, driver, protocol, start):
        self.driver = driver; self.p = protocol; self.number = start
        reference = os.environ.get('UNICORN_LAB_NATIVE_PPO') == '1'
        if reference and (METHOD.feature is not None or METHOD.cost is not None or METHOD.switching):
            raise ValueError('Native-reference mode only supports the two controls')
        self.native_update = driver.calculate_gradients_ma_ppo if reference else modified_ppo(driver.calculate_gradients_ma_ppo)
        self.extra = None; self.summaries = None; self.worker_order = None
    def combine(self, jobs):
        buffers, metrics = self.driver.get_global_train_buffer(jobs)
        self.worker_order = [j[2]['id'] for j in jobs]
        self.summaries = [j[2].get('lab_summary') for j in jobs]
        if 'lab_extra' in jobs[0][2]:
            self.extra = {name: torch.cat([j[2]['lab_extra'][name] for j in jobs],
                          dim=2 if name == 'features' else 1) for name in jobs[0][2]['lab_extra']}
        return buffers, metrics
    def update(self, network, device, experience_buffers, **kwargs):
        start = time.monotonic(); self.number += 1
        with lease('gpu'):
            extra = {k: v.to(device) for k, v in self.extra.items()} if self.extra else {}
            METHOD.set_context(network, extra['features']) if METHOD.feature is not None else None
            METHOD.prepare(network, extra, self.p['cost_window'])
            try:
                values = self.native_update(network, device, experience_buffers, **kwargs)
                METHOD.after_update(network)
            finally: METHOD.clear(network)
            # These are training-target residuals, not claims of conditional value bias.
            old = experience_buffers[10] if network.ppo_variant == 'disppo' else None
            target = experience_buffers[9]
            diagnostic = {}
            if old is not None:
                diagnostic = dict(old_quantile_mean=float(old.mean()), old_quantile_spread=float((old[..., -1]-old[..., 0]).mean()),
                    old_mean_training_target_residual=float((old.mean(-1)-target.mean(-1)).mean()))
            row = dict(completed_updates=self.number, worker_order=self.worker_order,
                       native_metrics=dict(zip(['policy_loss', 'value_loss', 'entropy', 'actor_gradient_norm',
                       'critic_gradient_norm', 'clip_fraction', 'actor_vae_loss', 'critic_vae_loss',
                       'actor_contrastive_loss', 'critic_contrastive_loss'], map(float, values))),
                       workers=self.summaries, mechanism=METHOD.stats, critic=diagnostic,
                       update_wall_seconds=time.monotonic()-start,
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
            with (CASE/'training.jsonl').open('a') as f: f.write(json.dumps(row, allow_nan=False)+'\n')
        self.extra = None
        METHOD.extra = {}
        return values


def install_evaluator(cls):
    original = cls.evaluate
    def evaluate(self, index, seed):
        if not PASSIVE: return original(self, index, seed)
        tr = Traffic(self.env, detail=True); hidden = None; inputs = None
        quantiles = []; actor_observations = []
        def actor(module, args, output):
            nonlocal inputs
            inputs = args[:4]
            phase = args[1].detach().cpu().numpy()
            if phase.ndim == 4: phase = phase[0]
            tr.capture(phase)
            tr.policies.append(output[0].detach().cpu().numpy().reshape(len(self.env.tls_list), -1))
            actor_observations.append(args[0].detach().cpu().numpy())
        hook = self.local_network.register_forward_hook(actor)
        second_step = self.env.step_a_sumo_step; step = self.env.step
        def advance():
            result = second_step(); tr.second(); return result
        def action(a):
            nonlocal hidden
            # Critic diagnostic has its own RNG and recurrent state; Actor stream is protected.
            device = self.device
            devices = [device.index or 0] if device.type == 'cuda' else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                torch.set_rng_state(torch.Generator(device='cpu').manual_seed(190001+len(tr.actions)).get_state())
                if device.type == 'cuda':
                    generator = torch.Generator(device=device).manual_seed(190001+len(tr.actions))
                    torch.cuda.set_rng_state(generator.get_state(), device)
                METHOD.set_context(self.local_network, torch.as_tensor(np.asarray(tr.rows[-1:]), device=device))
                neighbors = torch.as_tensor(list(self.env.get_neighbor_actions(a).values()), dtype=torch.float32, device=device)
                try: pred, hidden, *_ = self.local_network.forward_v(*inputs, hidden, neighbors, 1)
                finally: METHOD.clear(self.local_network)
                quantiles.append(pred.detach().cpu().numpy().reshape(len(self.env.tls_list), -1))
            result = step(a); tr.after_action(a, result); return result
        self.env.step = action; self.env.step_a_sumo_step = advance
        try:
            result = original(self, index, seed)
            folder = self.run.root/'traffic'; folder.mkdir(exist_ok=True)
            arrays = tr.arrays(); arrays['quantiles'] = np.asarray(quantiles)
            arrays['observations'] = np.asarray(actor_observations)
            np.savez_compressed(folder/f'seed_{seed}.npz', **arrays)
            report = tr.summary(); report.update(traffic_seed=int(seed), tls_order=list(self.env.tls_list),
                blocked_proxy='Stopped rear within 7.5m of downstream lane entry, sampled at decision boundaries.',
                finite_return_limit='Use complete observed windows only; no tail zero padding or infinite-return bias claims.')
            (folder/f'seed_{seed}.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            return result
        finally:
            hook.remove(); self.env.step = step; self.env.step_a_sumo_step = second_step
    cls.evaluate = evaluate
