"""Check DisPPO math, real production updates, test losses and exact recovery."""
import copy
from pathlib import Path
import time

from harness import (ROOT, activate, collect, equal, forward, launch,
                     model, parser, prepare_targets, scalar_targets, seed, sha, step, window, write)


def math_checks():
    import torch
    from disppo import OrderedQuantileOffsets, distributional_gae, quantile_huber_loss
    records = {}
    seed(791)
    head = OrderedQuantileOffsets(7, 17, .1).double()
    feature = torch.randn(13, 7, dtype=torch.float64)
    initial = head(feature)
    torch.testing.assert_close(initial[:, -1] - initial[:, 0], torch.full((13,), 1.6, dtype=torch.float64))
    optimizer = torch.optim.Adam(head.parameters(), lr=.01)
    for _ in range(4):
        optimizer.zero_grad()
        (head(feature) - torch.linspace(-3, 2, 17)).square().mean().backward()
        optimizer.step()
    offsets = head(feature)
    assert (offsets[:, 1:] >= offsets[:, :-1]).all()
    torch.testing.assert_close(offsets.mean(-1), torch.zeros(13, dtype=torch.float64), atol=1e-14, rtol=0)
    records['ordered_zero_mean_offsets_before_and_after_learning'] = True
    q = torch.sort(torch.randn(15, 4, 17, dtype=torch.float64) * 20, dim=-1).values
    reward = -torch.rand(15, 4, dtype=torch.float64) * 10
    bootstrap = torch.randn(4, 17, dtype=torch.float64)
    terminal = torch.zeros_like(reward, dtype=torch.bool)
    terminal[6, 0] = True
    advantage, target = distributional_gae(reward, q, bootstrap, .95, .95, terminal)
    expected_a, expected_g = scalar_targets(reward, q.mean(-1), bootstrap.mean(-1), .95, .95, terminal)
    torch.testing.assert_close(advantage, expected_a, atol=1e-11, rtol=1e-11)
    _, target_one = distributional_gae(reward, q, bootstrap, .95, 1., terminal)
    torch.testing.assert_close(target_one.mean(-1), expected_g, atol=1e-11, rtol=1e-11)
    all_terminal = torch.ones_like(terminal)
    _, terminal_target = distributional_gae(reward, q, bootstrap, .95, .95, all_terminal)
    torch.testing.assert_close(terminal_target, reward[..., None].expand_as(q))
    qr = q.clone().requires_grad_()
    rt = reward.clone().requires_grad_()
    bt = bootstrap.clone().requires_grad_()
    a, t = distributional_gae(rt, qr, bt, .95, .95)
    assert not t.requires_grad and not a.requires_grad
    targets = target.clone().requires_grad_()
    quantile_huber_loss(qr, targets, q).backward()
    assert targets.grad is None and qr.grad is not None and torch.isfinite(qr.grad).all()
    records['dgae_matches_scalar_gae'] = float((advantage - expected_a).abs().max())
    records['lambda_one_matches_bootstrapped_discount_return'] = True
    records['true_terminals_and_detached_targets'] = True
    probes = []
    for kappa in (1., 5., 10.):
        center = torch.tensor(0., requires_grad=True)
        pred = center.expand(1, 17)
        (.5 * quantile_huber_loss(pred, torch.full_like(pred, -100.), pred.detach(), kappa)).backward()
        probes.append({'kappa': kappa, 'weighted_center_gradient': float(center.grad)})
    records['illustrative_huber_gradients_not_training_measurements'] = probes
    # Compare against the author's pure functions without importing the LLM stack.
    import ast
    import importlib.util
    spec = importlib.util.spec_from_file_location('optimization_author_audit', ROOT / 'tests/method_comparison/audit.py')
    # Only extract this function; the audit module itself has unrelated imports.
    tree = ast.parse(Path(spec.origin).read_text())
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'author_disppo_check')
    import math
    import types
    import hashlib
    ns = {'ast': ast, 'torch': torch, 'types': types, 'math': math,
          'hashlib': hashlib, 'ROOT': ROOT, 'distributional_gae': distributional_gae,
          'quantile_huber_loss': quantile_huber_loss}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(spec.origin), 'exec'), ns)
    records['author_reference'] = ns['author_disppo_check']()
    return records


def real_checks(dataset, output):
    import torch
    import driver_unicorn as driver
    from parameters import NETWORK_PARAMS as P
    from model_io import atomic_save, capture_rng, restore_rng
    batch = window(dataset['records'][0], 0, 8)
    records = {}
    seed(511)
    base = model(dataset)
    quantile = model(dataset, 'disppo')
    for name, value in base.state_dict().items():
        equal(value, quantile.state_dict()[name])
    rng = capture_rng()
    with torch.no_grad():
        scalar, _ = forward(base, batch)
        restore_rng(rng)
        qscalar, (q, *_) = forward(quantile, batch)
    equal(scalar, qscalar)
    torch.testing.assert_close(q.mean(-1), scalar, atol=2e-5, rtol=2e-6)
    records['real_network_common_weights_and_scalar_center'] = True

    # Native production driver is the independent oracle for helper losses.
    # Its final Actor optimizer step captures the exact starting RNG for Critic.
    for variant, kind in [('unicorn', 'C0'), ('disppo', 'C3')]:
        native = model(dataset, variant)
        helper = copy.deepcopy(native)
        data = [x.clone() for x in batch['buffers']]
        data[8] = batch['scalar_advantage']
        data[9] = batch['reference'] if variant == 'unicorn' else batch['qtarget']
        if variant == 'disppo':
            data.append(batch['old_q'])
        saved_rng = []
        actor_step = native.actor_optimizer.step

        def capture_step(*args, **kwargs):
            result = actor_step(*args, **kwargs)
            saved_rng.append(capture_rng())
            return result

        native.actor_optimizer.step = capture_step
        seed(6101)
        result = driver.calculate_gradients_ma_ppo(native, 'cpu', data)
        assert all(torch.isfinite(torch.tensor(x)) for x in result)
        restore_rng(saved_rng[-1])
        for _ in range(P.K_EPOCH):
            step(helper, batch, kind)
        equal(native.critic_network.state_dict(), helper.critic_network.state_dict())
        equal(native.critic_optimizer.state_dict(), helper.critic_optimizer.state_dict())
        records[f'{variant}_helper_matches_native_six_epoch_update_and_adam_exactly'] = True
        print(f'[PASS] {variant}: real rollout data, native six-epoch PPO update, helper Critic exact', flush=True)

    base = model(dataset)
    hybrid = model(dataset, 'disppo')
    seed(6121)
    rng = capture_rng()
    step(base, batch, 'C0')
    restore_rng(rng)
    step(hybrid, batch, 'hybrid', eta=0.)
    for name, value in base.critic_network.state_dict().items():
        equal(value, hybrid.critic_network.state_dict()[name])
    # Compare Adam by parameter name, because the extra head changes optimizer IDs.
    hybrid_params = dict(hybrid.critic_network.named_parameters())
    for name, parameter in base.critic_network.named_parameters():
        equal(base.critic_optimizer.state[parameter], hybrid.critic_optimizer.state[hybrid_params[name]])
    records['eta_zero_common_critic_weights_and_adam_exact'] = True
    positive = model(dataset, 'disppo')
    step(positive, batch, 'hybrid', eta=.01)
    assert positive.critic_network.quantile_head.delta.weight.grad.abs().sum() > 0
    records['positive_eta_updates_quantile_head'] = True

    # Four Critic updates continuous vs two + disk checkpoint + two, including RNG.
    continuous = model(dataset, 'disppo')
    resumed = model(dataset, 'disppo')
    seed(6191)
    start_rng = capture_rng()
    for _ in range(4):
        step(continuous, batch, 'hybrid', eta=.01)
    end_rng = capture_rng()
    restore_rng(start_rng)
    for _ in range(2):
        step(resumed, batch, 'hybrid', eta=.01)
    path = output / 'recovery.pt'
    atomic_save({'weights': resumed.state_dict(), 'optimizer': resumed.critic_optimizer.state_dict(),
                 'rng': capture_rng()}, path)
    saved = torch.load(path, map_location='cpu')
    resumed = model(dataset, 'disppo')
    resumed.load_state_dict(saved['weights'])
    resumed.critic_optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng'])
    for _ in range(2):
        step(resumed, batch, 'hybrid', eta=.01)
    equal(continuous.state_dict(), resumed.state_dict())
    equal(continuous.critic_optimizer.state_dict(), resumed.critic_optimizer.state_dict())
    equal(end_rng, capture_rng())
    records['test_local_critic_resume_weights_adam_rng_exact'] = True
    records['scope'] = 'Recovery checks cover the fixed-data Critic harness; no new on-policy trainer exists yet.'
    return records, base


def evaluation_check(dataset, network, output):
    from run_paths import RunPaths
    from utils import set_env
    from model_io import atomic_save, weights_snapshot
    from evaluator_rl import Evaluator
    run = RunPaths((output / 'evaluation_smoke').resolve(), 'evaluate', 'Unicorn')
    run.data.mkdir(parents=True)
    run.simulation.mkdir()
    env = set_env(0, run, test=True, network='grid_network_5_5')
    env.max_test_step = 300
    try:
        path = output / 'updated_scalar.pkl'
        atomic_save(weights_snapshot(network, env, 'Unicorn', 1), path)
        evaluator = Evaluator(env, network, run)
        evaluator.load_model(path)
        seed(6571)
        evaluator.evaluate(0, 32499)
        evaluator.output_eval_data()
        assert (run.data / 'metrics.json').exists()
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()
    import shutil
    shutil.rmtree(run.simulation)
    return {'seconds': 300, 'metrics_written': True, 'performance_evidence': False}


def worker(args):
    activate(args)
    started = time.monotonic()
    report = {'status': 'running', 'device': 'cpu'}
    try:
        report['math'] = math_checks()
        print('[PASS] math, terminal handling, loss gradients and author reference', flush=True)
        dataset = collect(args.checkpoint, args.output, [32341, 32342], [32343, 32344])
        report['trajectories_sha256'] = sha(args.output / 'trajectories.pt')
        prepare_targets(dataset)
        report['real_updates'], updated = real_checks(dataset, args.output)
        report['evaluation_smoke'] = evaluation_check(dataset, updated, args.output)
        import ray
        import torch
        assert not ray.is_initialized() and not torch.cuda.is_initialized()
        report['isolation'] = {'ray_initialized': False, 'cuda_initialized': False}
        report['collection'] = dataset['collection']
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - started
        write(args.output / 'results.json', report)
    print('[PASS] check.py: all checks passed', flush=True)


def main():
    args = parser(__doc__).parse_args()
    if args.worker:
        worker(args)
    else:
        launch(args, 'check.py')


if __name__ == '__main__':
    main()
