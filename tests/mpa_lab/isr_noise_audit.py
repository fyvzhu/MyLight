"""Frozen CPU ISR/PPO audit on common saved histories. Never updates weights.

Only substitutes randn_like during the Actor's VAE call. Production, frozen
sources, original rollouts and checkpoints are read-only. See NOISE_AUDIT.md.
"""
import argparse
from contextlib import contextmanager
import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch
from torch.distributions import Categorical

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ('unicorn', 'phase_pool', 'movement_attn', 'mpa',
           'readout_attn', 'traffic_pool', 'traffic_attn', 'traffic_attn_norm')


def validate_policy(p):
    if p.ndim < 2 or not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError('Expected finite nonnegative phase probabilities')
    if not torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=2e-6, rtol=2e-6):
        raise ValueError('Phase probabilities must sum to one')


def sample_actions(p, uniform):
    validate_policy(p)
    if uniform.shape != p.shape[:-1] or ((uniform < 0) | (uniform >= 1)).any():
        raise ValueError('One private uniform [0,1) per decision is required')
    cdf = Categorical(p).probs.cumsum(-1)
    cdf[..., -1] = 1.
    return (uniform[..., None] >= cdf).sum(-1)


def metric_arrays(old, new, actions, advantages=None):
    validate_policy(old); validate_policy(new)
    if old.shape != new.shape or actions.shape != old.shape[:-1]:
        raise ValueError('Policy/action shapes differ')
    if actions.dtype != torch.long or ((actions < 0) | (actions >= old.shape[-1])).any():
        raise ValueError('Invalid phase action')
    p, q = Categorical(old), Categorical(new)
    # Match native Categorical.log_prob, including its machine-epsilon floor.
    log_ratio = q.log_prob(actions) - p.log_prob(actions)
    ratio = log_ratio.exp()
    take = actions[..., None]
    if (old.gather(-1, take) <= 0).any():
        raise ValueError('Recorded action is illegal under the phase mask')
    values = dict(ratio=ratio, log_ratio=log_ratio,
                  policy_tv=(p.probs - q.probs).abs().sum(-1) * .5,
                  full_policy_kl=(p.probs * (p.logits - q.logits)).sum(-1).clamp_min(0),
                  greedy_change=(old.argmax(-1) != new.argmax(-1)).float(),
                  old_action_probability=old.gather(-1, take).squeeze(-1),
                  new_action_probability=new.gather(-1, take).squeeze(-1))
    if advantages is not None:
        if advantages.shape != actions.shape or not torch.isfinite(advantages).all():
            raise ValueError('Finite common advantages must match actions')
        clipped = ratio.clamp(.8, 1.2)
        values['surrogate_truncation'] = (((advantages > 0) & (ratio > 1.2)) |
                                          ((advantages < 0) & (ratio < .8))).float()
        values['surrogate_loss_gap'] = (ratio * advantages - torch.minimum(
            ratio * advantages, clipped * advantages)).clamp_min(0)
    return {k: v.detach().cpu().numpy().reshape(-1) for k, v in values.items()}


def summarize(values):
    r = np.asarray(values['ratio'], dtype=np.float64)
    lr = np.asarray(values['log_ratio'], dtype=np.float64)
    out = dict(decisions=int(r.size), ratio_mean=float(r.mean()), ratio_std=float(r.std()),
               ratio_abs_error=float(np.abs(r - 1).mean()), ratio_max_error=float(np.abs(r - 1).max()),
               outside_fraction=float(((r < .8) | (r > 1.2)).mean()),
               approx_kl=float(-lr.mean()), k3_kl=float(np.maximum(r - 1 - lr, 0).mean()),
               ratio_quantiles={str(q): float(np.quantile(r, q)) for q in (0., .01, .05, .5, .95, .99, 1.)})
    for key in ('policy_tv', 'full_policy_kl', 'greedy_change'):
        out[key] = float(np.asarray(values[key], dtype=np.float64).mean())
    floor = np.finfo(np.float32).eps
    for name in ('old', 'new'):
        out[name + '_action_probability_floor_fraction'] = float((values[name + '_action_probability'] < floor).mean())
    if 'surrogate_truncation' in values:
        out['surrogate_truncation_fraction'] = float(values['surrogate_truncation'].mean())
        out['surrogate_loss_gap_mean'] = float(values['surrogate_loss_gap'].mean())
    return out


@contextmanager
def prescribed_noise(epsilon):
    calls = []
    def replacement(x, *args, **kwargs):
        if args or kwargs or x.device.type != 'cpu' or x.shape != epsilon.shape:
            raise ValueError(f'ISR epsilon mismatch: expected {tuple(epsilon.shape)}, got {tuple(x.shape)}')
        calls.append(tuple(x.shape))
        return epsilon.to(dtype=x.dtype)
    with patch.object(torch, 'randn_like', replacement):
        yield
    if len(calls) != 1:
        raise ValueError(f'Expected exactly one full-phase ISR draw, got {len(calls)}')


def forward_history(actor, bank, epsilon, stepwise):
    obs, phase, attrs, masks = (bank[k] for k in ('observations', 'phase', 'attrs', 'masks'))
    t, n = obs.shape[:2]; p = masks.shape[-1]
    if epsilon.shape != (t, n, p, actor.vae_hidden_dim):
        raise ValueError('Need full [time, junction, candidate phase, latent] epsilon')
    if stepwise:
        policies = []; hidden = None
        for i in range(t):
            with prescribed_noise(epsilon[i]):
                policy, hidden, *_ = actor(obs[i], phase, attrs, masks, hidden, 1)
            policies.append(policy)
        return torch.cat(policies, 0)
    with prescribed_noise(epsilon.reshape(t * n, p, -1)):
        policy, *_ = actor(obs, phase[None].expand(t, -1, -1, -1),
                           attrs[None].expand(t, -1, -1, -1),
                           masks[None].expand(t, -1, -1), None, 1)
    return policy


def locations(method):
    if method == 'unicorn':
        return ROOT / 'tests/disppo_lab/results/screen_v2', ROOT / 'tests/disppo_lab/results/screen_v2/cases/unicorn'
    study = HERE / 'results' / ('screen_v2' if method in METHODS[1:4] else 'traffic_v3_full')
    return study, study / 'cases' / method


def prepare(output, repeats, seed):
    from common import read, write, sha
    output.mkdir(parents=True, exist_ok=False)
    data_dir = output / 'inputs'; data_dir.mkdir()
    reference = locations('unicorn')[1]
    meta = HERE / 'results/screen_v2/cases/mpa/train/validation/update_00000300/attention'
    layout = read(meta / 'layout.json')
    with np.load(meta / 'seed_2000.npz') as saved:
        valid = saved['valid_movements'].copy()
        counts = saved['incoming_lane_multiplicity'].copy()
    banks = []
    for update in (100, 200, 300):
        source = reference / 'traces' / f'update_{update:08d}_worker_0.npz'
        with np.load(source) as a:
            obs, actions, advantages = (a[k].copy() for k in ('buffer_0', 'buffer_1', 'buffer_8'))
            static = []
            for key in ('buffer_3', 'buffer_4', 'buffer_5'):
                x = a[key]
                assert np.array_equal(x, np.broadcast_to(x[0], x.shape)), key
                static.append(x[0].copy())
            assert a['tls_ids'].tolist() == layout['tls_ids']
        masks, phase, attrs = static
        assert np.array_equal(phase, np.asarray([layout['phase_movements'][tls] for tls in layout['tls_ids']]))
        assert np.array_equal(masks, np.asarray([layout['phase_masks'][tls] for tls in layout['tls_ids']]))
        name = f'bank_{update}.npz'
        np.savez_compressed(data_dir / name, observations=obs, actions=actions, advantages=advantages,
                            masks=masks, phase=phase, attrs=attrs, valid=valid, counts=counts)
        noise_files = []
        for pair in range(repeats):
            generator = torch.Generator(device='cpu').manual_seed(seed + update * 100 + pair)
            shape = (*obs.shape[:2], masks.shape[-1], 20)
            noise_name = f'noise_{update}_{pair}.npz'
            np.savez_compressed(data_dir / noise_name, old=torch.randn(shape, generator=generator).numpy(),
                                fresh=torch.randn(shape, generator=generator).numpy(),
                                uniform=torch.rand(obs.shape[:2], generator=generator).numpy())
            noise_files.append(dict(file=noise_name, sha256=sha(data_dir / noise_name)))
        banks.append(dict(update=update, file=name, sha256=sha(data_dir / name), source=str(source),
                          source_sha256=sha(source), shape=list(obs.shape), noise=noise_files))
    write(output / 'inputs.json', dict(banks=banks, seed=seed, repeats=repeats, layout_sha256=sha(meta / 'layout.json'),
                                     metadata_sha256=sha(meta / 'seed_2000.npz')))


def worker(output, method, endpoint):
    from common import read, write, sha, shared
    from types import SimpleNamespace
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    study, folder = locations(method)
    protocol = read(study / 'protocol.json')
    shared.verify_files(study / 'native', protocol['native_hashes'])
    shared.verify_files(folder / 'source', read(folder / 'manifest.json')['source_hashes'])
    # Require the native Actor to be identical across all comparison groups.
    native = study / 'native/models/Unicorn.py'
    assert sha(native) == sha(HERE / 'results/screen_v2/native/models/Unicorn.py')
    stage = folder / 'stages/300'; complete = read(stage / 'complete.json')
    checkpoint = stage / (endpoint + '.pkl')
    assert sha(checkpoint) == complete['checkpoint_hashes'][checkpoint.name]
    saved = torch.load(checkpoint, map_location='cpu')
    update = complete['best_update'] if endpoint == 'best_att' else 300
    assert saved['completed_updates'] == update
    schema = saved['schema']; assert schema['input_dim'] == [12, 8] and schema['int_vec_dim'] == 55
    spec = importlib.util.spec_from_file_location('audit_frozen_actor', native)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    actor = module.ActorNet(schema['input_dim'], 25, schema['int_vec_dim'])
    holder = SimpleNamespace(actor_network=actor, actor_optimizer=torch.optim.Adam(actor.parameters(), lr=1e-4), actor_lr=1e-4)
    inputs = read(output / 'inputs.json')
    with np.load(output / 'inputs' / inputs['banks'][0]['file']) as data:
        valid = torch.from_numpy(data['valid'].copy()); counts = torch.from_numpy(data['counts'].copy())
        common_phase = data['phase'].copy(); common_mask = data['masks'].copy()
    if method != 'unicorn':
        sys.path.insert(0, str(folder / 'source'))
        from movement import attach_actor
        attach_actor(holder, method, valid, counts, protocol['mpa'])
        actor.mpa.record = False; actor.mpa.diagnose = False; actor.mpa.probe = None
    actor.load_state_dict({k[len('actor_network.'):]: v for k, v in saved['model_state_dict'].items()
                           if k.startswith('actor_network.')}, strict=True)
    actor.eval(); actor.requires_grad_(False)
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    # Geometry and candidate phase order must match the common bank.
    net = folder / 'train/simulation/worker_0/grid_network_5_5/grid_network_5_5.net.xml'
    reference_net = locations('unicorn')[1] / 'train/simulation/worker_0/grid_network_5_5/grid_network_5_5.net.xml'
    assert sha(net) == sha(reference_net)
    with np.load(folder / 'traces/update_00000300_worker_0.npz') as data:
        assert np.array_equal(data['buffer_4'][0], common_phase)
        assert np.array_equal(data['buffer_3'][0], common_mask)
    del saved
    started = time.monotonic(); episodes = []; all_arrays = {}; max_control = 0.
    for entry in inputs['banks']:
        bank_path = output / 'inputs' / entry['file']; assert sha(bank_path) == entry['sha256']
        with np.load(bank_path) as data:
            bank = {k: torch.from_numpy(data[k].copy()) for k in ('observations', 'phase', 'attrs', 'masks', 'actions', 'advantages')}
        advantage = bank['advantages']; advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        for pair, noise_info in enumerate(entry['noise']):
            path = output / 'inputs' / noise_info['file']; assert sha(path) == noise_info['sha256']
            with np.load(path) as data:
                e1, e2, uniform = (torch.from_numpy(data[k].copy()) for k in ('old', 'fresh', 'uniform'))
            rng = torch.get_rng_state().clone()
            with torch.no_grad():
                old = forward_history(actor, bank, e1, True)
                reused = forward_history(actor, bank, e1, False)
                fresh = forward_history(actor, bank, e2, False)
            assert torch.equal(rng, torch.get_rng_state()), 'Audit consumed global policy RNG'
            control = float((old - reused).abs().max()); max_control = max(max_control, control)
            assert control < 2e-5, f'Step/batch mismatch: {control}'
            sampled = sample_actions(old, uniform)
            views = {'sampled': (sampled, None), 'recorded': (bank['actions'], advantage)}
            metrics = {}; raw = {'old_policy': old.numpy(), 'fresh_policy': fresh.numpy(), 'reused_policy': reused.numpy(),
                                 'sampled_actions': sampled.numpy(), 'recorded_actions': bank['actions'].numpy(),
                                 'common_advantages': advantage.numpy()}
            for condition, new in (('fresh', fresh), ('reuse', reused)):
                metrics[condition] = {}
                for view, (actions, adv) in views.items():
                    arrays = metric_arrays(old, new, actions, adv)
                    summary = summarize(arrays); metrics[condition][view] = summary
                    key = condition + '_' + view
                    all_arrays.setdefault(key, []).append(arrays)
                    raw.update({key + '_' + k: v for k, v in arrays.items()})
                    if condition == 'reuse':
                        assert summary['ratio_max_error'] < 1e-3 and summary['outside_fraction'] == 0
            np.savez_compressed(output / f'{method}_{endpoint}_bank_{entry["update"]}_pair_{pair}.npz', **raw)
            episodes.append(dict(bank_update=entry['update'], pair=pair, probability_control_max_error=control, metrics=metrics))
            print('[Noise audit]', method, endpoint, entry['update'], pair,
                  'fresh sampled ratio std', round(metrics['fresh']['sampled']['ratio_std'], 5),
                  'elapsed', round(time.monotonic() - started, 1), 's', flush=True)
    assert all(torch.equal(before[k], v) for k, v in actor.state_dict().items())
    assert not holder.actor_optimizer.state and all(p.grad is None for p in actor.parameters())
    assert not torch.cuda.is_initialized()
    aggregate = {key: summarize({k: np.concatenate([a[k] for a in items]) for k in items[0]})
                 for key, items in all_arrays.items()}
    result = dict(method=method, endpoint=endpoint, checkpoint_update=update, checkpoint_sha256=sha(checkpoint),
                  source_native_sha256=sha(native), geometry_sha256=sha(net),
                  ppo_updates=0, optimizer_steps=0, parameters_unchanged=True, rng_unchanged=True,
                  cuda_initialized=False, max_reuse_probability_error=max_control, seconds=time.monotonic()-started,
                  aggregate=aggregate, episodes=episodes)
    write(output / f'{method}_{endpoint}.json', result)


def report(output, jobs):
    from common import read, write
    results = [read(output / f'{method}_{endpoint}.json') for method, endpoint in jobs]
    write(output / 'report.json', dict(ppo_updates=0, optimizer_steps=0, results=results,
                                     inputs=read(output / 'inputs.json')))
    repeats = read(output / 'inputs.json')['repeats']
    with (output / 'summary.csv').open('w', newline='') as stream:
        fields = ['method', 'endpoint', 'checkpoint_update', 'condition', 'action_view', 'decisions',
                  'ratio_mean', 'ratio_std', 'ratio_abs_error', 'outside_fraction', 'policy_tv',
                  'full_policy_kl', 'greedy_change', 'surrogate_truncation_fraction']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for r in results:
            for condition in ('fresh', 'reuse'):
                for view in ('sampled', 'recorded'):
                    stats = r['aggregate'][condition + '_' + view]
                    writer.writerow({**{k: r[k] for k in fields[:3]}, 'condition': condition,
                                     'action_view': view, **{k: stats.get(k, '') for k in fields[5:]}})
    lines = ['# ISR噪声与PPO首次更新一致性审计', '',
             '冻结检查点；0 PPO更新、0 optimizer.step、CPU单线程，无SUMO。所有模型共用Unicorn第100/200/300轮Worker0的完整239步观测前缀。',
             f'每段历史从初始GRU状态开始逐步计算旧策略，再全序列重放；每段{repeats}对独立噪声，全部候选相位的20维ε均明确保存。',
             '同一模型、同一噪声对的权重、观测、GRU历史和动作完全一致。重新采样与复用组只改变ε。', '',
             '## 同预算第300轮：由各模型旧策略采样动作', '',
             '共用私有均匀随机数，各模型根据自身旧策略采样动作；同一模型两组保持该动作不变。TV/KL使用完整动作分布。', '',
             '|模型|Ratio std|平均绝对偏差|超界比例|TV|完整KL|贪心动作变化|复用最大Ratio误差|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    def row(r):
        f = r['aggregate']['fresh_sampled']; c = r['aggregate']['reuse_sampled']
        return f"|{r['method']}@{r['checkpoint_update']}|{f['ratio_std']:.6f}|{f['ratio_abs_error']:.6f}|{f['outside_fraction']:.3%}|{f['policy_tv']:.6f}|{f['full_policy_kl']:.6f}|{f['greedy_change']:.3%}|{c['ratio_max_error']:.3g}|"
    lines += [row(r) for r in results if r['endpoint'] == 'final']
    lines += ['', '## best与final不同的补充检查', '', '检查点训练轮数不同，不能混为同预算比较。', '',
              '|模型|Ratio std|平均绝对偏差|超界比例|TV|完整KL|贪心动作变化|复用最大Ratio误差|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    lines += [row(r) for r in results if r['endpoint'] == 'best_att']
    lines += ['', '## 全部模型使用相同的历史记录动作', '',
              '这些动作可能在其他模型下概率极低。下表属于固定输入探针，不能直接解释为该模型真实训练时的裁剪率。',
              '“实际截断”检验PPO min项是否采用截断分支：A>0且r>1.2，或A<0且r<0.8；',
              '共同优势来自该Unicorn轨迹buffer_8，仅在本条轨迹内标准化，未重建6Worker整体归一化，不是各模型自身优势。', '',
              '|模型|端点|Ratio std|超界比例|给定共同优势的实际截断|旧动作概率低于浮点floor|',
              '|---|---|---:|---:|---:|---:|']
    for r in results:
        f = r['aggregate']['fresh_recorded']
        lines.append(f"|{r['method']}@{r['checkpoint_update']}|{r['endpoint']}|{f['ratio_std']:.6f}|{f['outside_fraction']:.3%}|{f['surrogate_truncation_fraction']:.3%}|{f['old_action_probability_floor_fraction']:.3%}|")
    lines += ['', '## 解释范围', '',
              '- 复用全部相位ε是数值一致性对照，不等于训练修复后一定提高ATT。',
              '- 当前检查点与历史采样策略可能不同；重新计算参考旧策略，不拿历史buffer_2当作本检查点的旧logp。',
              '- 原样保留Categorical.log_prob的float32概率floor；记录其发生比例。',
              '- Ratio均值接近1不能排除离散；完整KL、TV不依赖所选动作。',
              f'- 时间步与路口不作为独立统计样本；三段既有轨迹及{repeats}对噪声只是描述性诊断，不是多训练种子的显著性结论。',
              '- 所有模型均检查源码/检查点哈希、几何与相位顺序、参数与全局RNG不变；控制组要求Ratio最大误差<0.001且零超界。',
              '- 支持定位固定权重下的噪声影响，不能证明此前MPA交通退化由此造成；未重新评测ATT，也未改动任何训练机制。', '',
              '逐轨迹逐重复指标、Ratio分位数、近似KL、k3估计见report.json及各模型JSON；原始策略/Ratio/噪声保存在NPZ。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    print('[Report]', output / 'report.md', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=90317)
    parser.add_argument('--worker', choices=METHODS)
    parser.add_argument('--endpoint', choices=('final', 'best_att'), default='final')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    if not output.is_relative_to(HERE / 'results'):
        raise ValueError('Outputs must be isolated under tests/mpa_lab/results')
    if args.worker:
        worker(output, args.worker, args.endpoint); return
    from common import read
    if not args.resume:
        if args.repeats < 1: raise ValueError('Need at least one independent noise pair')
        prepare(output, args.repeats, args.seed)
    else:
        inputs = read(output / 'inputs.json')
        if (inputs['repeats'], inputs['seed']) != (args.repeats, args.seed):
            raise ValueError('Frozen audit noise settings differ')
    jobs = [(m, 'final') for m in dict.fromkeys(args.methods)]
    for m in dict.fromkeys(args.methods):
        if read(locations(m)[1] / 'stages/300/complete.json')['best_update'] != 300:
            jobs.append((m, 'best_att'))
    for method, endpoint in jobs:
        if args.resume and (output / f'{method}_{endpoint}.json').exists(): continue
        subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--output', str(output),
                        '--worker', method, '--endpoint', endpoint], cwd=ROOT, check=True)
    report(output, jobs)


if __name__ == '__main__':
    main()
