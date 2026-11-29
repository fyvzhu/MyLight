"""Conditional Monte Carlo diagnostics, with fixed-traffic and finite-horizon limits."""
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from offline import metrics, ridge_fit_predict
from stage_common import digest, read, sha, write


def decompose(returns, atoms):
    """returns [K,A], quantile atoms [K,D,A,N]; no joint-network quantile claim."""
    r, q = np.asarray(returns, float), np.asarray(atoms, float)
    if r.ndim != 2 or q.ndim != 4 or q.shape[0] != len(r) or q.shape[2] != r.shape[1] or len(r) < 2:
        raise ValueError('At least two matched continuations required')
    if not np.isfinite(r).all() or not np.isfinite(q).all():
        raise ValueError('Nonfinite continuation samples')
    prediction = q.mean((0, 1, 3))
    bias = prediction - r.mean(0)
    variance = r.var(0).mean()
    bias_squared = (bias**2).mean()
    mse = ((r-prediction)**2).mean()
    np.testing.assert_allclose(mse, variance+bias_squared, atol=1e-10)
    residual = (q.mean((1, 3)) - r).mean(1)
    sem = residual.std(ddof=1)/np.sqrt(len(r))
    half = float(student_t.ppf(.975, len(r)-1)*sem)
    levels = np.array([.1, .25, .5, .75, .9])
    # Mixture of quantile atoms across sampled neighbors and Critic latents.
    # Averaging quantile curves would not produce mixture quantiles.
    mixed = q.transpose(2, 0, 1, 3).reshape(r.shape[1], -1)
    curve = np.quantile(mixed, levels, axis=1).T
    coverage = (r[..., None] <= curve[None]).mean((0, 1))
    return {'continuations': len(r), 'prediction_network_mean': float(prediction.mean()),
            'sample_network_return_mean': float(r.mean()), 'mean_prediction_bias': float(bias.mean()),
            'fixed_prediction_mse': float(mse), 'return_sample_variance_component': float(variance),
            'squared_mean_bias_component': float(bias_squared),
            'bias_component_fraction': float(bias_squared/mse) if mse > 1e-12 else None,
            'residual_network_mean_MC_standard_error': float(sem),
            'exploratory_t_interval_mean_bias': [float(residual.mean()-half), float(residual.mean()+half)],
            'critic_latent_std_network_mean': float(q.mean((2, 3)).std(1).mean()),
            'policy_future_std_network_return': float(r.mean(1).std(ddof=1)),
            'mixture_levels': levels.tolist(), 'mixture_pooled_empirical_coverage': coverage.tolist(),
            'mixture_pooled_absolute_coverage_gap': float(np.abs(coverage-levels).mean()),
            'top_positive_bias_agent_indices': np.argsort(-bias)[:5].tolist(),
            'top_positive_bias_values': np.sort(bias)[::-1][:5].tolist(),
            'limits': ['Sample variance component is not proven irreducible environmental noise.',
                       't interval assumes approximate normality and is exploratory with few continuations.',
                       'Fixed traffic/simulator seed: only future policy randomness is resampled.',
                       'Mixture quantiles approximate quantile atoms, not an exact continuous distribution.',
                       'Mean of local distributions is not the network-return distribution.']}


def information_probe(records, horizon):
    """Only replicate zero has dense causal feature series; split entire traffic seeds."""
    seeds = sorted({r['traffic_seed'] for r in records})
    if len(seeds) < 3:
        return {'status': 'insufficient_traffic_groups', 'traffic_groups': len(seeds)}
    kinds = ('quantiles', 'actor_encoding', 'raw_observation_summary', 'physical', 'actor_and_physical')
    folds = []
    for held in seeds:
        tr, te = [r for r in records if r['traffic_seed'] != held], [r for r in records if r['traffic_seed'] == held]
        target = np.concatenate([r['cost'][horizon] for r in tr])
        truth = np.concatenate([r['cost'][horizon] for r in te])
        row = {'heldout_traffic_seed': held, 'metrics': {}}
        for kind in kinds:
            x = np.concatenate([r['features'][kind] for r in tr])
            xt = np.concatenate([r['features'][kind] for r in te])
            prediction = np.maximum(0., ridge_fit_predict(x, target, xt, ridge=.1))
            row['metrics'][kind] = metrics(prediction, truth)
        folds.append(row)
    return {'status': 'exploratory_cross_traffic_probe', 'folds': folds,
            'macro_rmse': {k: float(np.mean([f['metrics'][k]['rmse'] for f in folds])) for k in kinds},
            'limits': ['Global mean/std pooling of node encodings is centralized information, not an existing decentralized Actor input.',
                       'Raw observation summaries are lossy; worse probe error does not prove information absent from full observations.',
                       'Same traffic prefixes/overlapping windows remain correlated; fold splitting is by traffic seed.',
                       'Supervised cost prediction success is not a traffic policy improvement.']}


def summarize(output, protocol, until):
    output = Path(output)
    opt = protocol['options']
    groups, feature_records = [], {'baseline': [], 'disppo': []}
    for method in ('baseline', 'disppo'):
        for traffic in opt['traffic_seeds']:
            for anchor in opt['anchors']:
                rows, arrays = [], []
                for k in range(until):
                    path = output / 'branches' / f'{method}_{traffic}_{anchor}_{k:02d}.json'
                    row = read(path)
                    expected_case = {'traffic_seed': traffic, 'anchor_seconds': anchor, 'replicate': k,
                                     'future_latent_seed': 61001+101*k, 'future_action_seed': 71003+103*k}
                    if (row['status'] != 'passed' or row['identity'] != digest(protocol)
                            or sha(path.with_suffix('.npz')) != row['arrays_sha256']
                            or row['case'] != expected_case or row['method'] != method
                            or row['optimizer_updates'] != 0 or not row['weights_unchanged']):
                        raise ValueError('Invalid or corrupted continuation record')
                    with np.load(path.with_suffix('.npz')) as source:
                        arrays.append({name: source[name] for name in source.files})
                    rows.append(row)
                if len({r['prefix_fingerprint'] for r in rows}) != 1 or len({r['actor_embedding_sha256'] for r in rows}) != 1:
                    raise ValueError('Not the same recurrent state/history across continuations')
                group = {'method': method, 'traffic_seed': traffic, 'anchor_seconds': anchor,
                         'continuations': until, 'same_prefix_verified': True, 'horizons': {}}
                for h in opt['horizons']:
                    returns = np.stack([a[f'return_{h}'] for a in arrays])
                    atoms = np.stack([a['q_atoms'] for a in arrays])
                    group['horizons'][str(h)] = decompose(returns, atoms)
                groups.append(group)
                a = arrays[0]
                features = {'quantiles': a['quantile_feature_series'],
                            'actor_encoding': np.column_stack([a['quantile_feature_series'][:, :3], a['actor_feature_series']]),
                            'raw_observation_summary': np.column_stack([a['quantile_feature_series'][:, :3], a['observation_feature_series']]),
                            'physical': a['physical_feature_series'],
                            'actor_and_physical': np.column_stack([a['actor_feature_series'], a['physical_feature_series']])}
                feature_records[method].append({'traffic_seed': traffic, 'features': features,
                    'cost': {h: a[f'cost_target_series_{h}'] for h in opt['horizons']}})
    result = {'status': 'conditional_stage_complete_requires_review', 'replicates_completed': until,
              'maximum_planned_replicates': opt['max_replicates'], 'groups': groups,
              'information_probes': {m: {str(h): information_probe(v, h) for h in opt['horizons']}
                                     for m, v in feature_records.items()},
              'optimizer_updates': 0, 'best_model_selection_changed': False,
              'training_candidate_selected': False,
              'next_step': 'Review repeatable bias versus policy variation, horizon sensitivity, and same-information/privileged cost probes before specifying ONE 100-update candidate.',
              'training_not_started': True}
    write(output / f'conditional_stage_{until}.json', result)
    lines = ['# 同历史状态的 DisPPO 条件续跑诊断', '',
             f'每个模型/交通种子/锚点已完成 {until} 次续跑，预留上限 {opt["max_replicates"]} 次。',
             '全部历史前缀与原轨迹一致；同组 Actor GRU 状态及确定性编码一致。',
             '仅改变锚点之后的策略随机数，不重新训练，也不改变 best_model。', '',
             '|模型|交通种子|锚点/s|视野/步|预测偏差|固定预测 MSE|回报样本方差项|均值偏差平方项|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for group in groups:
        for h, row in group['horizons'].items():
            lines.append(f'|{group["method"]}|{group["traffic_seed"]}|{group["anchor_seconds"]}|{h}|'
                         f'{row["mean_prediction_bias"]:+.3f}|{row["fixed_prediction_mse"]:.3f}|'
                         f'{row["return_sample_variance_component"]:.3f}|{row["squared_mean_bias_component"]:.3f}|')
    lines += ['', '误差单位为折扣回报，不是秒。方差分解是本次样本恒等式，不证明噪声不可消除。',
              'MSE、样本方差及偏差平方先逐路口计算再平均；整体平均偏差的平方不等于表中偏差平方项。',
              '正偏差表示相对这些有限回报样本偏乐观；t 区间仅为探索性蒙特卡洛不确定性描述。',
              '两种模型的状态由各自策略到达，不能当成同一个物理状态下的 Critic 胜负。',
              '成本预测探针及其原始折分见 JSON。额外物理信息、集中池化编码的收益不能直接当作原 Actor 可用的收益。',
              '当前不自动选风险系数或启动训练；结果复核后再确定单个候选及三组 100 轮初筛。']
    (output / 'conditional_report.md').write_text('\n'.join(lines) + '\n')
    return result
