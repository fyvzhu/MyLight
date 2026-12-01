"""Short correctness checks; --runtime adds isolated real SUMO/Ray smoke runs."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

from common import HERE, ROOT, METHODS, case_dir, child_env, command, freeze, inventory, read_json, write_json


def equal(a, b):
    import torch
    import numpy as np
    if torch.is_tensor(a):
        assert torch.equal(a, b), f'Tensor differs: {a.shape}'
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b, (a, b)


def unit_checks(gpu=False):
    import yaml
    config = yaml.safe_load((ROOT/'config.yaml').read_text())
    config.update(ppo_variant='unicorn', advanced_vae=False, aes=False, clipping='fixed_clipping')
    config['training'] = dict(mode='single', seed=0, networks=[dict(name='grid_network_5_5', workers=1)])
    os.environ['UNICORN_SETTINGS_JSON'] = json.dumps(config)
    sys.path.insert(0, str(ROOT))
    import torch
    import driver_unicorn as driver
    import parameters as settings
    from evaluation import seed_policy
    from mechanism import Auxiliary, instrument, reference_kl, select_phase, selected_mu, validate_sequence
    from model_io import capture_rng, restore_rng
    torch.set_num_threads(1)
    cfg = dict(latent_dim=20, ema_decay=.99, td_discount=.5, initial_gradient_ratio=.05,
               initialization_seed=81031, coefficient_bounds=[1e-8, 1.0], learning_rate=2e-4)
    device = torch.device('cuda' if gpu else 'cpu')
    seed_policy(881)
    n, t, p, movements, attrs = (25, 239, 4, 12, 55) if gpu else (3, 7, 4, 12, 55)
    def make_model():
        return driver.Unicorn([movements, 8], n, attrs, 2e-4, 1e-5, ppo_variant='unicorn').to(device)
    model = make_model()
    obs = torch.randn(t+1, n, movements, 8, device=device)
    phase = torch.randn(t, n, p, movements, device=device)
    attr = torch.randn(t, n, p, attrs, device=device)
    mask = torch.zeros(t, n, p, device=device); mask[..., -1] = 1
    actions = torch.randint(0, p-1, (t, n), device=device)
    buffers = [obs[:-1], actions, torch.full((t,n), -1.1, device=device), mask, phase, attr,
               obs[1:], torch.zeros(t,n,movements,device=device), torch.randn(t,n,device=device),
               torch.randn(t,n,device=device)]
    validate_sequence(buffers[0], buffers[6], phase, attr, mask, actions)
    try:
        validate_sequence(buffers[0].flip(0), buffers[6], phase, attr, mask, actions)
    except ValueError:
        pass
    else:
        raise AssertionError('Broken time alignment was accepted')
    invalid = actions.clone(); invalid[0,0] = p-1
    try:
        validate_sequence(buffers[0], buffers[6], phase, attr, mask, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('Masked action accepted')
    rng = capture_rng()
    helper = Auxiliary(model.actor_network, 'isr_td', cfg).to(device)
    equal(rng, capture_rng())
    # Selected deterministic mu equals the native executed-phase mu, to FP tolerance.
    with torch.no_grad():
        native = model(buffers[0], phase, attr, mask, None)[3]
        actual = selected_mu(model.actor_network, buffers[0], phase, attr, actions)
        torch.testing.assert_close(actual, select_phase(native, actions), rtol=1e-5, atol=1e-6)
    helper.begin(buffers, device)
    loss = helper.prediction_loss()
    grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
    used = [name for (name, _), g in zip(model.named_parameters(), grads) if g is not None]
    assert used and all(name.startswith(('actor_network.linear_vae.', 'actor_network.linear_mean.')) for name in used), used
    assert all(not p.requires_grad and p.grad is None for module in helper.targets() for p in module.parameters())
    mu, logvar = torch.randn(5,3,20, dtype=torch.double), torch.randn(5,3,20, dtype=torch.double)*.1
    mu.requires_grad_(); logvar.requires_grad_()
    original = -.5*(1+logvar-mu.square()-logvar.exp()).sum()
    normalized = reference_kl(mu, logvar, 15)
    torch.testing.assert_close(original, normalized, atol=1e-12, rtol=1e-12)
    for a,b in zip(torch.autograd.grad(original,(mu,logvar),retain_graph=True),
                   torch.autograd.grad(normalized,(mu,logvar))):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    # Exact baseline regression against the original production update, including RNG and Adam.
    initial = copy.deepcopy(model.state_dict())
    native_model, checked_model = make_model(), make_model()
    native_model.load_state_dict(initial); checked_model.load_state_dict(initial)
    rng = capture_rng()
    driver.calculate_gradients_ma_ppo(native_model, device, buffers)
    expected_rng = capture_rng()
    restore_rng(rng)
    baseline_helper = Auxiliary(checked_model.actor_network, 'baseline', cfg).to(device)
    baseline_helper.begin(buffers, device)
    instrument(driver.calculate_gradients_ma_ppo, baseline_helper)(checked_model, device, buffers)
    baseline_helper.finish()
    equal(native_model.state_dict(), checked_model.state_dict())
    equal(native_model.actor_optimizer.state_dict(), checked_model.actor_optimizer.state_dict())
    equal(native_model.critic_optimizer.state_dict(), checked_model.critic_optimizer.state_dict())
    equal(expected_rng, capture_rng())
    # Active auxiliary has exact model/head/EMA/Adam/RNG recovery across a full update boundary.
    active = make_model(); active.load_state_dict(initial)
    active_helper = Auxiliary(active.actor_network, 'isr_td', cfg).to(device)
    def update(net, aux):
        aux.begin(buffers, device)
        instrument(driver.calculate_gradients_ma_ppo, aux)(net, device, buffers)
        aux.finish()
    update(active, active_helper)
    boundary = copy.deepcopy(dict(model=active.state_dict(), aux=active_helper.state_dict(),
                                 actor=active.actor_optimizer.state_dict(), critic=active.critic_optimizer.state_dict(),
                                 rng=capture_rng()))
    # Real checkpoints are loaded on CPU before GPU model/optimizer restoration.
    import io
    serialized = io.BytesIO()
    torch.save(boundary, serialized)
    serialized.seek(0)
    boundary = torch.load(serialized, map_location='cpu')
    update(active, active_helper)
    final_rng = capture_rng()
    recovered = make_model(); recovered.load_state_dict(boundary['model'])
    recovered.actor_optimizer.load_state_dict(boundary['actor'])
    recovered.critic_optimizer.load_state_dict(boundary['critic'])
    recovered_helper = Auxiliary(recovered.actor_network, 'isr_td', cfg).to(device)
    recovered_helper.load_state_dict(boundary['aux'])
    restore_rng(boundary['rng'])
    update(recovered, recovered_helper)
    equal(active.state_dict(), recovered.state_dict())
    equal(active_helper.state_dict(), recovered_helper.state_dict())
    equal(active.actor_optimizer.state_dict(), recovered.actor_optimizer.state_dict())
    equal(active.critic_optimizer.state_dict(), recovered.critic_optimizer.state_dict())
    equal(final_rng, capture_rng())
    assert 0 < active_helper.coefficient <= 1
    assert active_helper.completed_updates == 2
    return dict(device=str(device), sequence_alignment_and_invalid_masks=True,
                kl_loss_and_gradient_equivalence=True, auxiliary_initialization_preserves_rng=True,
                executed_phase_mu_matches_native=True, actor_isr_only_gradients=True,
                native_baseline_weights_adam_rng_exact=True, full_update_resume_exact=True,
                native_epochs=settings.NETWORK_PARAMS.K_EPOCH, steps=t, junctions=n,
                calibrated_coefficient=active_helper.coefficient,
                target_initial_gradient_ratio=cfg['initial_gradient_ratio'])


def runtime_checks(folder):
    study = folder/'smoke'
    freeze(study, [0], smoke=True)
    from common import digest
    # Run one boundary, then resume all three to the second boundary. This also
    # exercises stage exports, native validation, CPU evaluation and shared probes.
    for until in (1, 2):
        command([HERE/'run.py', '--study', study, '--smoke', '--until', until],
                cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                log=folder/f'runtime_{until}.log', label=f'smoke-{until}')
    import torch
    from mechanism import select_phase
    snapshots = {}
    for method in METHODS:
        case = case_dir(study, method, 0)
        paths = sorted((case/'train/models/checkpoints').glob('checkpoint_????????.pkl'))
        assert len(paths) == 1 and '00000002' in paths[0].name
        saved = torch.load(paths[0], map_location='cpu')
        assert saved['completed_updates'] == saved['training_state']['isr_prediction']['completed_updates'] == 2
        for kind in ('traffic', 'representation'):
            assert (case/'stages/2'/f'{kind}.json').exists()
        snapshots[method] = digest(paths[0])
    # Restart after completion: no extra update or checkpoint rewrite.
    command([HERE/'run.py', '--study', study, '--smoke', '--until', 2],
            cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
            log=folder/'runtime_idempotent.log', label='smoke-idempotent')
    for method in METHODS:
        path = next((case_dir(study,method,0)/'train/models/checkpoints').glob('*.pkl'))
        assert digest(path) == snapshots[method]
    return dict(three_arms_real_sumo_ray=True, two_updates_and_real_resume=True,
                paired_initial_weights_and_first_rollout=True, rotating_checkpoint=True,
                real_validation_and_policy_evaluation=True, common_episode_heldout_probe=True,
                completed_restart_no_extra_training=True, performance_evidence=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='Also verify a full-length 239x25 CUDA batch')
    parser.add_argument('--output', type=Path, default=HERE/'results/checks')
    args = parser.parse_args()
    start = time.monotonic()
    before = inventory(ROOT)
    result = dict(cpu=unit_checks())
    print('[PASS] CPU objective/gradient/phase/RNG/exact resume checks', flush=True)
    if args.gpu:
        result['gpu'] = unit_checks(True)
        print('[PASS] CUDA full-sequence objective and exact resume checks', flush=True)
    if args.runtime:
        result['runtime'] = runtime_checks(args.output)
    after = inventory(ROOT)
    if after != before:
        changed = sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
        raise RuntimeError(f'Production inputs changed during checks; inspect {changed}')
    result.update(production_inputs_unchanged=True, new_dependencies=[],
                  wall_seconds=time.monotonic()-start, performance_claim=False)
    write_json(args.output/'checks.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
