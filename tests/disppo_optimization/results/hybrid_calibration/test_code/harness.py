"""CPU-only, test-local tools. Nothing here is imported by production code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CHECKPOINT = ROOT / 'tests/method_comparison/results/grid5x5_400/cases/baseline_seed_0/stages/100/endpoints/final.pkl'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def inventory(root):
    root = Path(root)
    files = list(root.glob('*.py')) + [root / 'config.yaml']
    for name in ('models', 'env', 'maps'):
        files += [p for p in (root / name).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return {str(p.relative_to(root)): sha(p) for p in sorted(files)}


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--source', type=Path, help=argparse.SUPPRESS)
    return p


def launch(args, script, extra=()):
    """Freeze inputs, run a low-priority CPU child, and verify original inputs."""
    import yaml
    label = Path(script).stem
    output = (args.output or HERE / 'results' / (label + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    before = inventory(ROOT)
    test_before = {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}
    shutil.copytree(HERE, output / 'test_code', ignore=shutil.ignore_patterns('results', '__pycache__'))
    source = output / 'source'
    source.mkdir()
    for p in ROOT.glob('*.py'):
        shutil.copy2(p, source / p.name)
    for name in ('env', 'models', 'maps'):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__'))
    config = yaml.safe_load((ROOT / 'config.yaml').read_text())
    config.update(ppo_variant='unicorn', aes=False, advanced_vae=False,
                  clipping='fixed_clipping', output_ild=False)
    config['training'] = {'mode': 'single', 'seed': 0,
                          'networks': [{'name': 'grid_network_5_5', 'workers': 1}]}
    config['sumo']['backend'] = 'libsumo'
    (source / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    checkpoint = args.checkpoint.resolve()
    shutil.copy2(checkpoint, output / 'policy.pkl')
    policy_hash = sha(checkpoint)
    if sha(output / 'policy.pkl') != policy_hash:
        raise RuntimeError('Checkpoint changed while being copied; choose a completed stage export')
    write(output / 'protocol.json', {
        'kind': label, 'checkpoint': str(checkpoint), 'checkpoint_sha256': policy_hash,
        'original_inputs': before, 'frozen_inputs': inventory(source),
        'test_scripts': test_before,
        'device': 'cpu', 'torch_threads': 1, 'ray_cluster_started': False,
        'config': config, 'arguments': {k: str(v) if isinstance(v, Path) else v
                                      for k, v in vars(args).items()}})
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'PYTHONDONTWRITEBYTECODE': '1', 'OMP_WAIT_POLICY': 'PASSIVE',
           'SUMO_HOME': str(ROOT.parent / 'software/sumo-1.16.0'),
           'PYTHONPATH': str(source)}
    env.pop('UNICORN_SETTINGS_JSON', None)
    command = [sys.executable, '-B', '-u', str(HERE / script), '--worker',
               '--source', str(source), '--output', str(output),
               '--checkpoint', str(output / 'policy.pkl'), *map(str, extra)]
    print(f'[{label}] CPU-only output: {output}', flush=True)
    code = None
    try:
        with (output / 'console.log').open('w') as log:
            child = subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
    finally:
        after = inventory(ROOT)
        changed = [name for name in set(before) | set(after)
                   if before.get(name) != after.get(name)]
        tests_unchanged = test_before == {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}
        write(output / 'isolation.json', {'production_inputs_unchanged': not changed,
              'changed_inputs': changed, 'checkpoint_unchanged': sha(checkpoint) == policy_hash,
              'test_scripts_unchanged': tests_unchanged, 'worker_exit_code': code})
    if changed or sha(checkpoint) != policy_hash or not tests_unchanged:
        raise RuntimeError(f'Input changes detected: {changed}')
    if code:
        raise RuntimeError(f'Test failed; see {output / "console.log"}')
    print(f'RESULTS: {output}', flush=True)
    return output


def activate(args):
    os.nice(10)
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available(), 'CPU isolation failed'


def seed(value):
    import random
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def equal(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), 'Tensor mismatch'
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), 'Array mismatch'
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b, (a, b)


def model(dataset, variant='unicorn'):
    import torch
    from models.Unicorn import Unicorn
    from parameters import NETWORK_PARAMS as P
    seed(8401)
    network = Unicorn(dataset['schema']['input_dim'], dataset['agents'],
                      dataset['schema']['int_vec_dim'], P.A_LR_Q, P.C_LR_Q,
                      ppo_variant=variant, disppo_config=dataset['disppo'])
    missing, extra = network.load_state_dict(dataset['weights'], strict=False)
    assert not extra
    if variant == 'unicorn':
        assert not missing
    else:
        assert missing and all('quantile_head.' in k for k in missing)
    return network


def collect(checkpoint, output, train_seeds, heldout_seeds):
    """Real complete frozen-policy rollouts, via a local Runner, never ray.init."""
    import torch
    import ray
    from runner_unicorn import Runner
    from run_paths import RunPaths
    from model_io import load_weights
    from parameters import NETWORK_PARAMS
    assert not ray.is_initialized()
    assert len(set(train_seeds + heldout_seeds)) == len(train_seeds + heldout_seeds)
    run = RunPaths((output / 'sampling').resolve(), 'train', 'Unicorn')
    run.model.mkdir(parents=True)
    run.simulation.mkdir()
    runner_class = Runner.__ray_metadata__.modified_class.__ray_actor_class__
    runner = runner_class(0, run)
    saved = load_weights(checkpoint, runner.local_network, runner.env, 'Unicorn', 'cpu')
    assert saved.get('ppo', {}).get('variant') == 'unicorn', 'Use a scalar baseline checkpoint'
    weights = {k: v.clone() for k, v in runner.local_network.state_dict().items()}
    records = []
    try:
        for index, traffic_seed in enumerate(train_seeds + heldout_seeds):
            seed(44000 + index)
            runner.env.random_seed = False
            runner.env.seed = traffic_seed
            runner.curr_episode = index
            split = 'train' if traffic_seed in train_seeds else 'heldout'
            print(f'[Collect] {split} SUMO seed={traffic_seed}, frozen policy, 3600 seconds', flush=True)
            metrics = runner.run_episode_single_threaded()
            states = [torch.stack(runner.experience_buffers[i]).clone() for i in (0, 5, 6, 4, 7)]
            record = {'seed': traffic_seed, 'split': split, 'states': states,
                      'buffers': [x.clone() for x in runner.return_buffers[:10]],
                      'rewards': torch.tensor(runner.experience_buffers[2], dtype=torch.float32)[:-1],
                      'rollout_metrics': metrics}
            assert states[0].shape[0] == 240 and record['rewards'].shape[0] == 239
            records.append(record)
            equal(weights, runner.local_network.state_dict())
            # Only this test's regenerable simulation files are removed.
            shutil.rmtree(run.simulation)
            run.simulation.mkdir()
    finally:
        if runner.env.simulator.isLoaded():
            runner.env.simulator.close()
    result = {'schema': saved['schema'], 'agents': runner.env.tls_agent_space,
              'weights': weights, 'disppo': dict(NETWORK_PARAMS.DISPPO),
              'checkpoint_sha256': sha(checkpoint), 'records': records,
              'collection': {'seconds': 3600, 'states': 240, 'transitions': 239,
                             'train_seeds': train_seeds, 'heldout_seeds': heldout_seeds,
                             'frozen_policy': True, 'actor_updates': 0}}
    torch.save(result, output / 'trajectories.pt')
    assert not ray.is_initialized()
    return result


def scalar_targets(rewards, values, bootstrap, gamma=.95, lam=.95, terminal=None):
    import torch
    with torch.no_grad():
        if terminal is None:
            terminal = torch.zeros_like(rewards, dtype=torch.bool)
        tail = torch.zeros_like(bootstrap)
        next_value = bootstrap
        advantage = []
        for t in reversed(range(len(rewards))):
            c = (~terminal[t]).to(values.dtype)
            tail = rewards[t] + gamma * c * next_value - values[t] + gamma * lam * c * tail
            advantage.append(tail)
            next_value = values[t]
        advantage = torch.stack(advantage[::-1])
        total = bootstrap
        returns = []
        for t in reversed(range(len(rewards))):
            total = rewards[t] + gamma * (~terminal[t]).to(values.dtype) * total
            returns.append(total)
        return advantage, torch.stack(returns[::-1])


def prepare_targets(dataset):
    """One common frozen Critic provides all bootstrap/reference targets."""
    import torch
    from disppo import distributional_gae
    from parameters import NETWORK_PARAMS as P
    network = model(dataset, 'disppo')
    for index, record in enumerate(dataset['records']):
        seed(88000 + index)
        with torch.no_grad():
            q, *_ = network.forward_v(*record['states'][:3], record['states'][3],
                                      None, record['states'][4], 1)
            value = q.mean(-1)
            _, returns = scalar_targets(record['rewards'], value[:-1], value[-1], P.GAMMA)
            advantage, qtarget = distributional_gae(record['rewards'], q[:-1], q[-1],
                                                   P.GAMMA, dataset['disppo']['gae_lambda'])
        record['reference'] = returns
        record['td_lambda'] = qtarget.mean(-1)
        record['qtarget'] = qtarget
        record['old_q'] = q[:-1]
        record['scalar_advantage'] = advantage
    return dataset


def window(record, start=0, length=None):
    end = len(record['rewards']) if length is None else start + length
    result = {key: value[start:end] for key, value in record.items()
              if key in ('reference', 'td_lambda', 'qtarget', 'old_q', 'scalar_advantage', 'rewards')}
    result['buffers'] = [x[start:end] for x in record['buffers']]
    return result


def forward(network, batch):
    """Expose the exact original scalar sum without mean-rounding or a new forward."""
    phases = []
    hook = network.critic_network.value_layer[2].register_forward_hook(
        lambda module, inputs, value: phases.append(value))
    b = batch['buffers']
    try:
        result = network.forward_v(b[0], b[4], b[5], b[3], None, b[7], 1)
    finally:
        hook.remove()
    scalar = phases[0].reshape(*b[3].shape).masked_fill(b[3].bool(), 0).sum(-1)
    return scalar, result


def losses(network, batch, kind, eta=0., kappa=1.):
    import torch
    from torch.nn import functional as F
    from disppo import quantile_huber_loss
    from parameters import NETWORK_PARAMS as P
    value, (q, _, prediction, mu, logvar) = forward(network, batch)
    b = batch['buffers']
    if kind == 'C3':
        raw_value = quantile_huber_loss(q, batch['qtarget'], batch['old_q'], kappa=kappa,
                                       value_clip=None)
    elif kind == 'C1':
        raw_value = (value - batch['td_lambda']).square().mean()
    elif kind == 'C2':
        raw_value = F.huber_loss(value, batch['reference'], delta=kappa)
    else:
        raw_value = (value - batch['reference']).square().mean()
    value_loss = P.VL_FACTOR * raw_value
    if kind == 'hybrid' and eta:
        targets = batch['reference'].unsqueeze(-1).expand_as(q)
        value_loss = value_loss + eta * quantile_huber_loss(q, targets, batch['old_q'], kappa=kappa)
    actions = b[1].unsqueeze(-1).unsqueeze(-1)
    prediction = prediction.gather(2, actions.expand(-1, -1, 1, prediction.size(-1))).reshape(
        prediction.size(0), prediction.size(1), -1)
    mu = mu.gather(2, actions.expand(-1, -1, 1, mu.size(-1))).reshape(mu.size(0), mu.size(1), -1)
    logvar = logvar.gather(2, actions.expand(-1, -1, 1, logvar.size(-1))).reshape(logvar.size(0), logvar.size(1), -1)
    vae = (b[6].reshape(prediction.shape) - prediction).square().mean() - .5 * (
        1 + logvar - mu.square() - logvar.exp()).sum()
    features = mu.reshape(mu.size(0), 1, -1, network.critic_network.vae_hidden_dim)
    t, meta, agents, dim = features.shape
    if t > P.CONTRASTIVE_BATCH:
        features = features[torch.randperm(t)[:P.CONTRASTIVE_BATCH]]
        t = P.CONTRASTIVE_BATCH
    features = features.permute(1, 2, 0, 3).reshape(meta, agents * t, dim)
    contrastive = 0
    for feature in features:
        shuffled = feature.reshape(agents, t, dim).clone()
        for agent in range(agents):
            order = torch.randperm(t)
            shuffled[agent] = feature.reshape(agents, t, dim)[agent, order]
        shuffled = shuffled.reshape(agents * t, dim)
        feature = F.normalize(feature, p=2, dim=1)
        shuffled = F.normalize(shuffled, p=2, dim=1)
        positive = (feature * shuffled).sum(1)
        negative = feature @ shuffled.T
        negative.masked_fill_(torch.eye(agents * t).bool(), -float('inf'))
        logits = torch.cat((positive[:, None], negative), 1) / P.CONTRASTIVE_TEMP
        contrastive = contrastive + F.cross_entropy(logits, torch.zeros(agents * t, dtype=torch.long))
    parts = {'value': value_loss, 'vae': P.PL_FACTOR * vae,
             'contrastive': P.CL_FACTOR * contrastive}
    parts['total'] = sum(parts.values())
    return parts, {'value': value, 'quantiles': q, 'raw_value_loss': raw_value}


def step(network, batch, kind, eta=0., kappa=1.):
    import torch
    from parameters import NETWORK_PARAMS as P
    network.critic_optimizer.zero_grad()
    parts, _ = losses(network, batch, kind, eta, kappa)
    parts['total'].backward()
    norm = torch.nn.utils.clip_grad_norm_(network.critic_network.parameters(), P.GRAD_CLIP)
    assert torch.isfinite(norm) and all(torch.isfinite(x).all() for x in parts.values())
    network.critic_optimizer.step()
    return {**{k: float(v.detach()) for k, v in parts.items()}, 'gradient_norm_before_clip': float(norm),
            'clipped': float(norm) > P.GRAD_CLIP}
