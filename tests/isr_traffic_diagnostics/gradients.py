"""Capture native PPO loss components on real frozen-policy SUMO rollouts, without stepping Adam."""
import argparse
import ast
import copy
import inspect
import os
from pathlib import Path
import textwrap
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

from support import (HERE, ROOT, DEFAULT_STUDY, configure, digest, inventory,
                     load_model, old_mechanism, read_json, write_json)


class Captured(Exception):
    pass


def intercept(original, observer):
    """Stop at the first Actor backward; use the actual native PPO/contrastive formulas."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    hits = []
    class Replace(ast.NodeTransformer):
        def visit_Expr(self, node):
            if ast.unparse(node) == 'actor_loss.backward()':
                hits.append(True)
                return ast.parse('_observe(locals())\nraise _Captured()').body
            return self.generic_visit(node)
    tree = Replace().visit(tree)
    if len(hits) != 1:
        raise ValueError('Native Actor update changed; review capture site')
    scope = dict(original.__globals__, _observe=observer, _Captured=Captured)
    exec(compile(ast.fix_missing_locations(tree), '<read-only loss capture>', 'exec'), scope)
    return scope[tree.body[0].name]


def capture(model, buffers, auxiliary=None):
    import torch
    import torch.nn.functional as F
    import driver_unicorn as driver
    old = old_mechanism()
    result = {}
    params = list(model.actor_network.linear_vae.parameters()) + list(model.actor_network.linear_mean.parameters())
    def observe(v):
        mu, logvar = v['mu'], v['logvar']
        kl = -.5*(1+logvar-mu.square()-logvar.exp()).sum()
        rec = F.mse_loss(v['prediction'], v['batch_target_prediction'].reshape_as(v['prediction']))
        losses = dict(ppo=v['policy_loss'], entropy=-v['el_factor']*v['entropy_loss'],
                      reconstruction=v['pl_factor']*rec, kl=v['pl_factor']*kl,
                      contrastive=v['cl_factor']*v['a_cl_loss'], base=v['actor_loss'])
        if auxiliary is not None:
            losses['auxiliary'] = auxiliary.coefficient*auxiliary.prediction_loss()
        gradients = {k: old.vector_grads(loss, params) for k, loss in losses.items()}
        norms = {k: float(g.norm()) for k, g in gradients.items()}
        variance_params = list(model.actor_network.linear_logvar.parameters())
        logvar_norms = {k:float(old.vector_grads(loss,variance_params).norm()) for k,loss in losses.items()}
        cosines = {}
        for a in gradients:
            cosines[a] = {b: float(F.cosine_similarity(gradients[a], gradients[b], dim=0))
                          if min(norms[a], norms[b]) > 1e-12 else None for b in gradients}
        count = mu.shape[0]*mu.shape[1]
        kl_vec = -.5*(1+logvar-mu.square()-logvar.exp()).sum(-1)
        # Compare identical reductions first; never silently reduce KL strength by sample count.
        equivalent = v['pl_factor']*count*kl_vec.mean()
        eq_grad = old.vector_grads(equivalent, params)
        torch.testing.assert_close(eq_grad, gradients['kl'], atol=1e-7, rtol=1e-5)
        result.update(losses={k:float(x.detach()) for k,x in losses.items()}, gradient_norms=norms,
            gradient_parameters='linear_vae + linear_mean, shared auxiliary path; logvar reported separately',
            logvar_gradient_norms=logvar_norms,
            gradient_cosines=cosines, selected_posterior=old.representation_stats(mu,logvar),
            kl_reduction=dict(valid_vectors=count, sum_to_mean_factor=count,
                native_sum_matches_count_times_mean=True,
                free_nats_0_1_fraction=float((kl_vec.detach()<.1).float().mean())),
            auxiliary_to_ppo=norms.get('auxiliary',0)/norms['ppo'] if norms['ppo']>1e-12 else None,
            auxiliary_to_base=norms.get('auxiliary',0)/norms['base'] if norms['base']>1e-12 else None)
    try:
        intercept(driver.calculate_gradients_ma_ppo, observe)(model, torch.device('cpu'), buffers)
    except Captured:
        pass
    else:
        raise RuntimeError('Failed to intercept Actor backward')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--until', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--traffic-seeds', type=int, nargs='+', default=[64021])
    parser.add_argument('--methods', nargs='+', choices=('baseline','isr_one_step','isr_td'),
                        default=['baseline','isr_one_step','isr_td'])
    parser.add_argument('--output', type=Path, default=HERE/'results/gradients')
    args = parser.parse_args()
    before, started = inventory(ROOT), time.monotonic()
    protocol = configure(args.previous_study)
    if not set(args.traffic_seeds) <= set(protocol['representation_seeds']):
        parser.error('Gradient diagnosis uses reserved representation seeds only')
    import numpy as np
    import torch
    import ray
    from evaluation import seed_policy
    from run_paths import RunPaths
    from runner_unicorn import Runner
    from parameters import TRAIN_PARAMS
    torch.set_num_threads(1)
    if ray.is_initialized():
        raise RuntimeError('Use a fresh process; this test does not start Ray')
    rows = []
    for method in args.methods:
        model, path = load_model(args.previous_study, method, args.seed, args.until, 'final')
        recovery = (args.previous_study/'cases'/f'{method}_seed_{args.seed}'/'train/models/checkpoints'/
                    f'checkpoint_{args.until:08d}.pkl')
        saved = torch.load(recovery, map_location='cpu')
        for k,value in saved['model_state_dict'].items():
            if not torch.equal(value, model.state_dict()[k]):
                raise ValueError('Auxiliary recovery does not match the requested final checkpoint')
        for traffic in args.traffic_seeds:
            folder = (args.output/method/f'traffic_{traffic}').resolve()
            run = RunPaths(folder, 'train', 'Unicorn')
            run.model.mkdir(parents=True, exist_ok=True)
            run.simulation.mkdir(exist_ok=True)
            runner = Runner.__ray_metadata__.modified_class.__ray_actor_class__(0, run)
            runner.local_network.load_state_dict(model.state_dict())
            runner.local_network.eval()
            def reset():
                env = runner.env
                env.set_world(traffic)
                for tls in env.tls_list:
                    env.tls_dict[tls].set_green_phase(0, env.sumo_steps_green_phase)
                env.reset_vars()
                return env.observe()
            runner.env.reset = reset
            seed_policy(20261)
            print(f'[Gradient] {method}, traffic={traffic}: frozen 3600s rollout, no optimizer updates', flush=True)
            try:
                runner.run_episode_single_threaded()
            finally:
                if runner.env.simulator.isLoaded():
                    runner.env.simulator.close()
            weights = {k:v.clone() for k,v in model.state_dict().items()}
            old = old_mechanism()
            helper = None
            if method != 'baseline':
                helper = old.Auxiliary(model.actor_network, method, protocol['auxiliary'])
                helper.load_state_dict(saved['training_state']['isr_prediction'])
                helper.begin(runner.return_buffers, torch.device('cpu'))
            seed_policy(941)
            row = capture(model, runner.return_buffers, helper)
            assert all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
            assert not model.actor_optimizer.state and not model.critic_optimizer.state
            row.update(method=method, traffic_seed=traffic, checkpoint_sha256=digest(path),
                recovery_sha256=digest(recovery), policy_seed=20261, gradient_rng_seed=941,
                auxiliary_coefficient=helper.coefficient if helper else None,
                decision_steps=runner.episode_step, worker_count=1,
                contract='one full native rollout; first PPO epoch loss; no optimizer steps; '
                         'KL batch count is 1 worker, original calibration used 6 workers')
            rows.append(row)
            print(f'[Gradient complete] {method}: aux/PPO={row["auxiliary_to_ppo"]}', flush=True)
    if inventory(ROOT) != before:
        raise RuntimeError('Production inputs changed')
    write_json(args.output/'report.json', dict(rows=rows, production_inputs_unchanged=True,
        wall_seconds=time.monotonic()-started, actor_updates=0, critic_updates=0,
        evidence_limit='one real rollout per checkpoint/seed; gradient interference clues, not causal proof'))
    lines=['# Native loss gradient diagnosis','',
        'One 3600s on-policy rollout per model, first PPO epoch, no Adam steps. One-worker KL sum; original calibration used six workers.','',
        '| Method | PPO norm | Reconstruction norm | KL norm | Contrastive norm | Auxiliary / PPO |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        norms=row['gradient_norms']
        lines.append(f'| {row["method"]} | '+' | '.join(f'{norms[k]:.4g}' for k in ('ppo','reconstruction','kl','contrastive'))+
                     f' | {row["auxiliary_to_ppo"]:.3f} |')
    lines+=['','All norms above use linear_vae + linear_mean. Logvar norms and pairwise cosines are in report.json.',
            'KL sum = valid sample count times mean verified with gradients. No performance or causal claims.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Complete] {args.output}/report.json', flush=True)


if __name__ == '__main__':
    main()
