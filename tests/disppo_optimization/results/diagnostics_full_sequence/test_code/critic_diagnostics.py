"""Fixed-policy, held-out-trajectory Critic diagnosis; no Actor training."""
import csv
import json
import math
from pathlib import Path
import time

from harness import (activate, equal, forward, launch, losses, model, parser,
                     prepare_targets, seed, sha, step, window, write)

GROUPS = {
    'C0': {'variant': 'unicorn', 'target': 'original bootstrapped discounted return', 'loss': 'MSE'},
    'C1': {'variant': 'unicorn', 'target': 'scalar TD(lambda=.95)', 'loss': 'MSE'},
    'C2': {'variant': 'unicorn', 'target': 'original bootstrapped discounted return', 'loss': 'Huber(kappa=1)'},
    'C3': {'variant': 'disppo', 'target': 'distributional TD(lambda=.95)', 'loss': 'Quantile Huber(kappa=1)'},
}


def distribution(value):
    x = value.detach().double().flatten()
    return {'mean': float(x.mean()), 'std': float(x.std(unbiased=False)),
            'min': float(x.min()), 'max': float(x.max())}


def metrics(network, records, kind, draws):
    import torch
    predictions, references, own_targets, spreads = [], [], [], []
    draw_errors = []
    with torch.no_grad():
        for record in records:
            batch = window(record)
            values = []
            for draw in range(draws):
                seed(104000 + record['seed'] * 7 + draw)
                value, (q, *_) = forward(network, batch)
                values.append(value)
                if network.ppo_variant == 'disppo':
                    spreads.append(q[..., -1] - q[..., 0])
            values = torch.stack(values)
            predictions.append(values.mean(0).flatten())
            references.append(batch['reference'].flatten())
            own_targets.append((batch['td_lambda'] if kind in ('C1', 'C3') else batch['reference']).flatten())
            draw_errors.append((values - batch['reference']).square().flatten())
    prediction, reference, own = map(torch.cat, (predictions, references, own_targets))
    error = reference - prediction
    variance = reference.var(unbiased=False)
    return {'rmse': float(error.square().mean().sqrt()),
            'rmse_including_latent_noise': float(torch.cat(draw_errors).mean().sqrt()),
            'ev': float(1 - error.var(unbiased=False) / variance) if variance > 1e-12 else None,
            'mean_bias': float((prediction - reference).mean()),
            'own_target_mean_rmse': float((prediction - own).square().mean().sqrt()),
            'prediction': distribution(prediction), 'reference': distribution(reference),
            'quantile_spread_mean': float(torch.cat([x.flatten() for x in spreads]).mean()) if spreads else None}


def gradient_probe(network, batch, kind, kappa=1.):
    """Weighted gradients on the shared backbone, measured before clipping."""
    import torch
    from parameters import NETWORK_PARAMS as P
    seed(115001)
    parts, values = losses(network, batch, kind, kappa=kappa)
    shared = [(name, p) for name, p in network.critic_network.named_parameters()
              if not name.startswith(('quantile_head.', 'value_layer.2.'))]
    vectors = {}
    for name in ('value', 'vae', 'contrastive'):
        gradients = torch.autograd.grad(parts[name], [p for _, p in shared],
                                        retain_graph=True, allow_unused=True)
        vectors[name] = torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                                   for (_, p), g in zip(shared, gradients)])
    norms = {name: float(v.norm()) for name, v in vectors.items()}
    auxiliary = vectors['vae'] + vectors['contrastive']
    value_norm, aux_norm = vectors['value'].norm(), auxiliary.norm()
    denominator = value_norm * aux_norm
    total = torch.autograd.grad(parts['total'], list(network.critic_network.parameters()), allow_unused=True)
    total_norm = torch.cat([g.flatten() for g in total if g is not None]).norm()
    error = ((batch['qtarget'].unsqueeze(-2) - values['quantiles'].unsqueeze(-1)) if kind == 'C3'
             else ((batch['td_lambda'] if kind == 'C1' else batch['reference']) - values['value']))
    result = {'weighted_losses': {name: float(v.detach()) for name, v in parts.items()},
              'shared_gradient_norms': norms,
              'value_to_auxiliary_gradient_ratio': float(value_norm / aux_norm) if aux_norm > 0 else None,
              'value_auxiliary_gradient_cosine': float((vectors['value'] @ auxiliary) / denominator)
                                                if denominator > 0 else None,
              'total_gradient_norm_before_clip': float(total_norm),
              'global_clip_scale': min(1., P.GRAD_CLIP / (float(total_norm) + 1e-6)),
              'residual': distribution(error),
              'residual_abs_gt_kappa_fraction': float((error.abs() > kappa).float().mean()),
              'kappa': kappa, 'timesteps': len(batch['rewards']),
              'agents': int(batch['rewards'].shape[1]), 'meta_workers': 1}
    return result


def report_text(report):
    lines = ['# Fixed-data Critic diagnosis', '',
             'These results measure Critic fitting, not traffic-control improvement.', '',
             '| Group | Initial held-out RMSE | Final held-out RMSE | Initial EV | Final EV | Clip fraction |',
             '|---|---:|---:|---:|---:|---:|']
    for name, result in report['groups'].items():
        first, last = result['history'][0]['heldout'], result['history'][-1]['heldout']
        lines.append(f'| {name} | {first["rmse"]:.4f} | {last["rmse"]:.4f} | '
                     f'{first["ev"]:.4f} | {last["ev"]:.4f} | {result["clip_fraction"]:.2%} |')
    lines += ['', '## Interpretation limits', '']
    lines += ['- ' + text for text in report['limits']]
    return '\n'.join(lines) + '\n'


def worker(args):
    activate(args)
    import torch
    import ray
    from parameters import NETWORK_PARAMS as P
    started = time.monotonic()
    report = {'status': 'running', 'device': 'cpu', 'groups': {}}
    try:
        dataset_path = args.dataset.resolve()
        previous = json.loads((dataset_path.parent / 'results.json').read_text())
        isolation = json.loads((dataset_path.parent / 'isolation.json').read_text())
        assert previous['status'] == 'passed' and isolation['production_inputs_unchanged']
        assert isolation['checkpoint_unchanged'] and isolation['worker_exit_code'] == 0
        assert isolation['test_scripts_unchanged']
        assert sha(dataset_path) == previous['trajectories_sha256'], 'Dataset hash mismatch'
        producer = json.loads((dataset_path.parent / 'protocol.json').read_text())
        current = json.loads((args.output / 'protocol.json').read_text())
        assert producer['frozen_inputs'] == current['frozen_inputs'], 'Dataset/source snapshot mismatch'
        dataset = torch.load(dataset_path, map_location='cpu')
        assert dataset['checkpoint_sha256'] == sha(args.checkpoint)
        assert dataset['disppo'] == dict(P.DISPPO)
        assert dataset['disppo']['gae_lambda'] == .95, 'This protocol fixes Critic lambda at .95'
        prepare_targets(dataset)
        training = [r for r in dataset['records'] if r['split'] == 'train']
        heldout = [r for r in dataset['records'] if r['split'] == 'heldout']
        assert len(training) >= 2 and len(heldout) >= 2
        assert not set(r['seed'] for r in training) & set(r['seed'] for r in heldout)
        report.update(dataset=str(dataset_path), dataset_sha256=sha(dataset_path),
                      checkpoint_sha256=dataset['checkpoint_sha256'],
                      train_seeds=[r['seed'] for r in training], heldout_seeds=[r['seed'] for r in heldout],
                      steps=args.steps, window=args.window, latent_draws=args.draws,
                      learning_rate=P.C_LR_Q, collection=dataset['collection'],
                      reward=distribution(torch.cat([r['rewards'] for r in training])),
                      reference_return=distribution(torch.cat([r['reference'] for r in training])),
                      limits=[
                          'One frozen baseline policy/critic from its 100-update checkpoint; warm-start diagnosis, not training from scratch.',
                          'Two training SUMO seeds and two held-out SUMO seeds; one initialization and fixed data only.',
                          'Reference targets are frozen, shared, and use a common endpoint bootstrap; they are not exact expected returns.',
                          f'Training uses {args.window}-state contiguous windows with reset GRU state; evaluation uses full 239-transition sequences. Shorter windows change recurrent context.',
                          'The Actor is unchanged. No ATT, queue, completion-rate improvement can be inferred.',
                          'Gradient probes use one full 239-transition worker trajectory; formal training uses six workers and sum-reduced VAE KL scales with batch size.',
                          'C1/C3 optimize TD(lambda) targets; worse error against the common discounted-return reference alone does not establish an inferior policy.',
                          'The optimized hybrid candidates have not received on-policy training in this stage.'])
        # Predeclared identical minibatch schedule for all four groups.
        schedule = []
        for index in range(args.steps):
            record = training[index % len(training)]
            cycle = index // len(training)
            start = (cycle * args.window) % (len(record['rewards']) - args.window + 1)
            schedule.append((index % len(training), start))
        report['schedule'] = schedule
        milestones = sorted({0, min(6, args.steps), args.steps // 2, args.steps})
        for kind, definition in GROUPS.items():
            network = model(dataset, definition['variant'])
            actor_before = {name: value.clone() for name, value in network.actor_network.state_dict().items()}
            result = {'definition': definition, 'history': [], 'updates': []}
            report['groups'][kind] = result
            print(f'[Diagnose] {kind}: {definition}', flush=True)
            result['initial_gradient_probe'] = gradient_probe(network, window(training[0]), kind)
            if kind == 'C3':
                result['kappa_probes_same_weights_and_batch'] = [
                    gradient_probe(network, window(training[0]), kind, kappa=k) for k in (1., 5., 10.)]
            for index in range(args.steps + 1):
                if index in milestones:
                    row = {'step': index, 'train': metrics(network, training, kind, args.draws),
                           'heldout': metrics(network, heldout, kind, args.draws)}
                    result['history'].append(row)
                    print(f'[Metrics] {kind} step={index}/{args.steps} '
                          f'heldout_RMSE={row["heldout"]["rmse"]:.4f} '
                          f'EV={row["heldout"]["ev"]:.4f}', flush=True)
                    write(args.output / 'results.json', report)
                if index == args.steps:
                    break
                trajectory, start = schedule[index]
                batch = window(training[trajectory], start, args.window)
                seed(97000 + index)
                result['updates'].append(step(network, batch, kind))
            result['clip_fraction'] = sum(x['clipped'] for x in result['updates']) / args.steps
            result['final_gradient_probe'] = gradient_probe(network, window(training[0]), kind)
            equal(actor_before, network.actor_network.state_dict())
            result['actor_unchanged'] = True
            assert all(math.isfinite(row['heldout']['rmse']) for row in result['history'])
        initial = [g['history'][0]['heldout']['rmse'] for g in report['groups'].values()]
        assert max(initial) - min(initial) < 1e-5, 'Initial prediction mismatch across groups'
        assert not ray.is_initialized() and not torch.cuda.is_initialized()
        report.update(status='passed', actor_updates=0, ray_initialized=False, cuda_initialized=False)
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - started
        write(args.output / 'results.json', report)
    (args.output / 'report.md').write_text(report_text(report))
    with (args.output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['group', 'step', 'split', 'rmse', 'ev', 'mean_bias',
                                                   'own_target_mean_rmse', 'rmse_including_latent_noise'])
        writer.writeheader()
        for kind, result in report['groups'].items():
            for row in result['history']:
                for split in ('train', 'heldout'):
                    writer.writerow({'group': kind, 'step': row['step'], 'split': split,
                                     **{key: row[split][key] for key in writer.fieldnames[3:]}})
    print('[PASS] critic_diagnostics.py: fixed-data diagnosis complete; no Actor updates', flush=True)


def main():
    p = parser(__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='trajectories.pt from a passed check.py run')
    p.add_argument('--steps', type=int, default=24, help='Critic optimizer steps per group, not PPO rounds')
    p.add_argument('--window', type=int, default=239,
                   help='239 preserves full production rollout context; shorter windows are a secondary sensitivity check')
    p.add_argument('--draws', type=int, default=3, help='Fixed latent samples per evaluation trajectory')
    args = p.parse_args()
    if args.steps < 2 or not 2 <= args.window <= 239 or args.draws < 1:
        p.error('steps >= 2, 2 <= window <= 239, draws >= 1 are required')
    if args.worker:
        worker(args)
    else:
        launch(args, 'critic_diagnostics.py', ['--dataset', args.dataset.resolve(), '--steps', args.steps,
                                             '--window', args.window, '--draws', args.draws])


if __name__ == '__main__':
    main()
