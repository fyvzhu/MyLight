"""Choose two auxiliary weights from training-data gradients, without on-policy training."""
import json
from pathlib import Path
from statistics import median
import time

from harness import activate, forward, launch, parser, prepare_targets, seed, sha, step, window, write


def fresh(dataset, variant, initialization_seed):
    from models.Unicorn import Unicorn
    from parameters import NETWORK_PARAMS as P
    seed(initialization_seed)
    return Unicorn(dataset['schema']['input_dim'], dataset['agents'], dataset['schema']['int_vec_dim'],
                   P.A_LR_Q, P.C_LR_Q, ppo_variant=variant, disppo_config=dataset['disppo'])


def gradient_pair(network, batch):
    import torch
    from disppo import quantile_huber_loss
    from parameters import NETWORK_PARAMS as P
    scalar, (q, *_) = forward(network, batch)
    mse = P.VL_FACTOR * (scalar - batch['reference']).square().mean()
    qr = quantile_huber_loss(q, batch['reference'][..., None].expand_as(q), q.detach(),
                             kappa=network.disppo_config['huber_kappa'])
    parameters = [p for name, p in network.critic_network.named_parameters()
                  if not name.startswith(('quantile_head.', 'value_layer.2.'))]
    def vector(loss, retain):
        grads = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=retain)
        return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                          for p, g in zip(parameters, grads)])
    g_mse, g_qr = vector(mse, True), vector(qr, False)
    a, b = float(g_mse.norm()), float(g_qr.norm())
    if min(a, b) < 1e-12:
        raise ValueError('Cannot calibrate from a zero shared-backbone gradient')
    return {'weighted_mse_gradient': a, 'unweighted_quantile_gradient': b,
            'mse_to_quantile_ratio': a/b, 'cosine': float((g_mse@g_qr)/(a*b))}


def worker(args):
    activate(args)
    import torch
    from critic_diagnostics import metrics
    started = time.monotonic()
    dataset_path = args.dataset.resolve()
    passed = json.loads((dataset_path.parent / 'results.json').read_text())
    assert passed['status'] == 'passed' and sha(dataset_path) == passed['trajectories_sha256']
    previous = json.loads((dataset_path.parent / 'protocol.json').read_text())
    current = json.loads((args.output / 'protocol.json').read_text())
    assert previous['frozen_inputs'] == current['frozen_inputs'], 'Re-collect data after production inputs change'
    dataset = torch.load(dataset_path, map_location='cpu')
    assert dataset['checkpoint_sha256'] == sha(args.checkpoint)
    prepare_targets(dataset)
    train = [r for r in dataset['records'] if r['split'] == 'train']
    heldout = [r for r in dataset['records'] if r['split'] == 'heldout']
    probes = []
    for initialization in (0, 31, 47):
        network = fresh(dataset, 'disppo', initialization)
        for index, record in enumerate(train):
            print(f'[Calibration] initialization={initialization}, train SUMO seed={record["seed"]}', flush=True)
            seed(116000 + index)
            probes.append({'initialization_seed': initialization, 'traffic_seed': record['seed'],
                           **gradient_pair(network, window(record))})
    scale = median(p['mse_to_quantile_ratio'] for p in probes)
    selected = {'low': round(.05*scale, 8), 'high': round(.20*scale, 8)}
    if not 0 < selected['low'] < selected['high']:
        raise ValueError('Invalid calibrated weights')
    report = {'status': 'running', 'selected_weights': selected,
              'target_shared_gradient_ratios': {'low': .05, 'high': .20},
              'probes': probes, 'dataset_sha256': sha(dataset_path),
              'production_inputs': current['original_inputs'],
              'formula': '0.5*MSE(V,G) + eta*QuantileHuber(q,G) + existing auxiliary losses',
              'selection': 'median gradient scale over 3 fresh initializations and 2 training trajectories only',
              'local_fits': {}, 'fit_steps': args.fit_steps,
              'limitations': 'Calibration observations come from one frozen policy. One Worker; actual six-Worker gradient ratios may differ. No Actor updates.'}
    for name, variant, kind, eta in [('baseline','unicorn','C0',0.),
                                    ('hybrid_low','disppo','hybrid',selected['low']),
                                    ('hybrid_high','disppo','hybrid',selected['high'])]:
        network = fresh(dataset, variant, 0)
        initial = metrics(network, heldout, 'C0', 1)
        for index in range(args.fit_steps):
            print(f'[Local fit] {name} Critic update {index+1}/{args.fit_steps}', flush=True)
            seed(117000+index)
            step(network, window(train[index % len(train)]), kind, eta)
        report['local_fits'][name] = {'initial_heldout': initial, 'final_heldout': metrics(network, heldout, 'C0', 1)}
    report.update(status='passed', wall_seconds=time.monotonic()-started)
    write(args.output / 'results.json', report)
    print(f'[PASS] calibrated eta_low={selected["low"]}, eta_high={selected["high"]}', flush=True)


def main():
    p = parser(__doc__)
    p.set_defaults(output=Path(__file__).resolve().parent/'results/hybrid_calibration')
    p.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parent/'results/check_verified/trajectories.pt')
    p.add_argument('--fit-steps', type=int, default=2)
    args = p.parse_args()
    if args.fit_steps < 1:
        p.error('--fit-steps must be positive')
    if args.worker:
        worker(args)
    else:
        launch(args, 'hybrid_diagnostics.py', ['--dataset', args.dataset.resolve(), '--fit-steps', args.fit_steps])


if __name__ == '__main__':
    main()
