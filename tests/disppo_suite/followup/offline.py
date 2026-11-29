"""Grouped, cross-traffic linear probes on existing arrays; not policy training."""
import argparse
import os
from pathlib import Path
import numpy as np
from stage_common import digest, read, write


FEATURES = ('clock', 'value', 'quantiles', 'physical', 'combined')


def causal_features(a):
    q = np.asarray(a['quantiles'], dtype=float)
    n = len(q)
    t = np.arange(n) * 15
    clock = np.column_stack([t / 3600, (t / 3600)**2, (t / 3600)**3])
    mean = -q.mean(axis=(1, 2))
    mass = np.minimum(1/q.shape[-1], np.maximum(0, .2-np.arange(q.shape[-1])/q.shape[-1])) / .2
    tail = -(q * mass).sum(-1).mean(1)
    premium = tail-mean if q.shape[-1] > 1 else np.zeros(n)
    widths = q[..., -1] - q[..., 0]
    spread = widths.mean(1)
    between = q.mean(-1).std(1)
    node_means = -q.mean(-1)
    value = np.column_stack([clock, mean, between, node_means.min(1), node_means.max(1)])
    # Physical inputs at decision START. No counters from the subsequent action.
    pending = np.zeros(n)
    pending[1:] = a['second_counters'][t[1:] - 1, 3]
    physical = np.column_stack([a['unfinished_start'][:n], pending,
        a['full_queue'][:n].mean(1), a['full_queue'][:n].max(1),
        a['downstream_occupancy'][:n].mean(1), a['downstream_occupancy'][:n].max(1)])
    return {'clock': clock, 'value': value,
            'quantiles': np.column_stack([value, premium, spread, widths.std(1)]),
            'physical': np.column_stack([clock, physical]),
            'combined': np.column_stack([value, premium, spread, widths.std(1), physical])}


def ridge_fit_predict(x, y, test, ridge=.01):
    """Standardization fitted on training traffic ONLY; fixed regularization."""
    x, y, test = np.asarray(x, float), np.asarray(y, float), np.asarray(test, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(test).all():
        raise ValueError('Nonfinite probe inputs')
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1e-8, sd, 1.)
    z, v = (x - mu)/sd, (test - mu)/sd
    center = y.mean()
    weights = np.linalg.solve(z.T @ z / len(z) + ridge*np.eye(z.shape[1]), z.T @ (y-center) / len(z))
    return center + v @ weights


def metrics(pred, truth):
    error = pred - truth
    return {'rmse': float(np.sqrt(np.mean(error**2))), 'mae': float(np.abs(error).mean()),
            'mean_bias': float(error.mean()), 'count': len(error)}


def grouped_probe(records, horizon):
    traffic = sorted({r['traffic_seed'] for r in records})
    if len(traffic) < 3:
        raise ValueError('Cross-traffic probes need at least three development traffic seeds')
    folds = []
    for held in traffic:
        train = [r for r in records if r['traffic_seed'] != held]
        test = [r for r in records if r['traffic_seed'] == held]
        row = {'heldout_traffic_seed': held, 'train_traffic_seeds': [s for s in traffic if s != held], 'features': {}}
        for kind in FEATURES:
            x = np.concatenate([r['features'][kind] for r in train])
            target = np.concatenate([r['cost'][horizon] for r in train])
            xt = np.concatenate([r['features'][kind] for r in test])
            yt = np.concatenate([r['cost'][horizon] for r in test])
            pred = np.maximum(0., ridge_fit_predict(x, target, xt))
            row['features'][kind] = metrics(pred, yt)
        folds.append(row)
    return {'folds': folds, 'macro_rmse': {kind: float(np.mean([r['features'][kind]['rmse'] for r in folds])) for kind in FEATURES}}


def execute(job):
    os.nice(10)
    reference, output = Path(job['reference']), Path(job['output'])
    options = job['options']
    data = {'baseline': [], 'disppo': []}
    for path in sorted((reference / 'trials').glob('*.json')):
        row = read(path)
        if row['case'].get('rng_mode', 'split') != 'split':
            continue  # Original failure replays are reserved for conditional branches, not duplicated in probe folds.
        with np.load(path.with_suffix('.npz')) as archive:
            a = {k: archive[k] for k in archive.files}
        n = len(a['quantiles'])
        costs = {h: np.array([a['demand_cost'][i:i+h].sum() / (15*h) for i in range(n)])
                 for h in options['horizons']}
        data[row['method']].append({'traffic_seed': row['case']['traffic_seed'],
                                    'features': causal_features(a), 'cost': costs})
    result = {'status': 'offline_probes_complete_branches_required', 'identity': job['identity'],
              'optimizer_updates_to_Unicorn': 0, 'methods': {},
              'target': 'Mean outstanding vehicles (inserted-not-arrived + pending), over next H decisions.',
              'regression': 'Fixed ridge .01 with training-fold-only standardization. Models fitted separately for each frozen policy.',
              'limits': ['Only three traffic seeds; exploratory cross-traffic prediction, not final policy generalization.',
                         'Overlapping windows and policy repetitions are not independent state samples.',
                         'Physical features contain global backlog/pending and lane data not certified available to the existing Actor.',
                         'Improvement from physical inputs does not prove the existing full observation or representation is insufficient.',
                         'No Actor or Critic weights are fitted here; these linear probes are not a new controller.']}
    for method, records in data.items():
        result['methods'][method] = {}
        for h in options['horizons']:
            result['methods'][method][str(h)] = grouped_probe(records, h)
            print(f'[Offline] {method} H={h} cost RMSE: {result["methods"][method][str(h)]["macro_rmse"]}', flush=True)
    write(output / 'offline.json', result)
    lines = ['# DisPPO 后续离线诊断', '', '已复用原 54 条分离随机数轨迹，未运行 SUMO、未更新策略。',
             '按整个交通种子留出；同一交通种子的全部策略重复与时间窗口只进入同一折。', '',
             '|模型|未来视野/步|仅时钟|时钟+均值|时钟+分位信息|时钟+物理状态|全部|', '|---|---:|---:|---:|---:|---:|---:|']
    for method, horizons in result['methods'].items():
        for h, values in horizons.items():
            r = values['macro_rmse']
            lines.append(f'|{method}|{h}|' + '|'.join(f'{r[k]:.3f}' for k in FEATURES) + '|')
    lines += ['', '表格为跨交通种子宏平均 RMSE，单位为未来平均未完成车辆数；越小越好。',
              'physical/combined 读取的是决策开始时的额外物理信息，不是未来观测。',
              '仅时钟用于检查固定需求曲线的可预测性；不能把这种预测能力误当新控制机制。',
              '这些结果不能独立区分回报随机性与系统性价值偏差；需要固定历史前缀的多次续跑。',
              '不会根据离线拟合结果自动启动 100/400 轮训练。']
    (output / 'offline_report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    execute(read(p.parse_args().job))
