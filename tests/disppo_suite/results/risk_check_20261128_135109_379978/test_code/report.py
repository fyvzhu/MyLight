"""Reports evidence and missing evidence, never silently chooses a new Actor."""
from pathlib import Path
import statistics
from common import HERE, digest, read, runtime_files, scripts, sha, write
from risk_math import factorial, tail_mean


def existing(output, reference):
    reference, output = Path(reference), Path(output)
    paired, hashes = {}, {}
    for method in ('baseline', 'disppo'):
        rows = {}
        for path in sorted((reference / 'repeated_evaluation' / method).glob('trial_*.json')):
            value = read(path)
            rows[(value['traffic_seed'], value['policy_seed'])] = value
            hashes[str(path)] = sha(path)
        paired[method] = rows
    if not paired['baseline'] or paired['baseline'].keys() != paired['disppo'].keys():
        raise ValueError('Existing repeated evaluation is missing or unpaired')
    seeds = sorted({k[0] for k in paired['baseline']})
    table = []
    for seed in seeds:
        keys = sorted(k for k in paired['baseline'] if k[0] == seed)
        a, b = [paired['baseline'][k] for k in keys], [paired['disppo'][k] for k in keys]
        differences = [y['metrics']['ATT'] - x['metrics']['ATT'] for x, y in zip(a, b)]
        table.append({'traffic_seed': seed, 'repetitions': len(keys),
                      'ATT_disppo_minus_baseline': statistics.mean(differences),
                      'worse_ATT_repetitions': sum(d > 0 for d in differences),
                      'completed_disppo_minus_baseline': statistics.mean(
                          y['metrics']['completed_vehicles'] - x['metrics']['completed_vehicles'] for x, y in zip(a, b))})
    result = {'status': 'existing_outputs_audited', 'source_hashes': hashes, 'paired': table,
              'existing_400_update_ranking': read(reference / 'recommendation.json')['recommended_method'],
              'missing_evidence': ['Existing records have no full per-state quantile predictions.',
                                   'Existing Critic anchors mainly cover the early part of the observation period.',
                                   'Existing policy_seed changes latent and action randomness together.'],
              'next_step': 'Separate RNG streams and collect full-window Critic probes; no new training yet.',
              'optimizer_updates': 0}
    write(output / 'existing_audit.json', result)
    lines = ['# DisPPO 风险改进：已有数据审计', '',
             '本报告只读引用原实验，不重选 best_model，不训练新模型。', '',
             '|交通种子|ATT 差值（DisPPO−基线）/s|退步次数|完成车辆差值|', '|---|---:|---:|---:|']
    for row in table:
        lines.append(f'|{row["traffic_seed"]}|{row["ATT_disppo_minus_baseline"]:+.3f}|'
                     f'{row["worse_ATT_repetitions"]}/{row["repetitions"]}|{row["completed_disppo_minus_baseline"]:+.2f}|')
    lines += ['', '需要补充：全时段分位数预测、有限视野敏感性、VAE/动作随机性独立重复。',
              '这些现有结果不足以直接批准风险 Actor 或确定风险系数。']
    (output / 'existing_report.md').write_text('\n'.join(lines) + '\n')
    return result


def analyse_study(output, protocol):
    output = Path(output)
    args = protocol['arguments']
    if (scripts() != protocol['scripts'] or runtime_files(output / 'source') != protocol['runtime_hashes']
            or sha(HERE.parent / 'suite_common.py') != protocol['launcher_sha256']
            or {p.name: sha(p) for p in (output / 'test_code').glob('*.py')} != protocol['scripts']):
        raise ValueError('Frozen scripts/runtime changed; do not mix diagnostic versions')
    for method, value in protocol['inputs'].items():
        if sha(output / 'inputs' / (method + '.pkl')) != value['sha256']:
            raise ValueError('Frozen model changed')
    paths = sorted((output / 'trials').glob('*.json'))
    records = []
    for path in paths:
        row = read(path)
        if row['identity'] != digest(protocol) or row['arrays_sha256'] != sha(path.with_suffix('.npz')):
            raise ValueError('Trial identity or array checksum mismatch')
        records.append(row)
    expected = 2 * len(args['traffic_seeds']) * (len(args['latent_seeds']) * len(args['action_seeds']) + 1)
    actual_keys = {(r['method'], r['case']['traffic_seed'], r['case']['latent_seed'], r['case']['action_seed'],
                    r['case'].get('rng_mode', 'split')) for r in records}
    expected_keys = {(m, t, v, a, 'split') for m in ('baseline', 'disppo') for t in args['traffic_seeds']
                     for v in args['latent_seeds'] for a in args['action_seeds']}
    expected_keys |= {(m, t, args['legacy_policy_seed'], args['legacy_policy_seed'], 'legacy_joint')
                     for m in ('baseline', 'disppo') for t in args['traffic_seeds']}
    if len(records) != expected or actual_keys != expected_keys or any(r['status'] != 'passed' for r in records):
        raise ValueError('Incomplete diagnosis; resume collection before generating the complete report')
    groups, phase = [], []
    for method in ('baseline', 'disppo'):
        for traffic in args['traffic_seeds']:
            rows = [r for r in records if r['method'] == method and r['case']['traffic_seed'] == traffic
                    and r['case'].get('rng_mode', 'split') == 'split']
            grid = {(r['case']['latent_seed'], r['case']['action_seed']): r for r in rows}
            result = {'method': method, 'traffic_seed': traffic, 'metrics': {}}
            for metric in ('ATT', 'completed_vehicles'):
                if metric == 'ATT' and any(r['metrics_at_observation_end']['completed_vehicles'] == 0 for r in rows):
                    result['metrics'][metric] = {'invalid': 'No completed trips in at least one cell'}
                    continue
                matrix = [[grid[(v, a)]['metrics_at_observation_end'][metric] for a in args['action_seeds']]
                          for v in args['latent_seeds']]
                result['metrics'][metric] = factorial(matrix)
            costs = [r['uncompleted_vehicle_seconds'] for r in rows]
            result.update(mean_uncompleted_vehicle_seconds=statistics.mean(costs),
                          worst20_uncompleted_vehicle_seconds=tail_mean(costs, .2, upper=True),
                          mean_pending_at_end=statistics.mean(r['counters_at_observation_end']['pending'] for r in rows),
                          mean_uncompleted_at_end=statistics.mean(r['counters_at_observation_end']['uncompleted_including_pending'] for r in rows))
            groups.append(result)
        h = str(max(args['horizons']))
        selected = [r for r in records if r['method'] == method]
        periods = selected[0]['critic']['horizons'][h]['periods'].keys()
        for name in periods:
            values = [r['critic']['horizons'][h]['periods'][name] for r in selected]
            phase.append({'method': method, 'period_seconds': name,
                          'mean_rmse': statistics.mean(v['rmse'] for v in values),
                          'mean_bias': statistics.mean(v['mean_bias'] for v in values),
                          'mean_coverage_gap': statistics.mean(v['mean_absolute_coverage_gap'] for v in values)
                          if values[0]['quantile_count'] > 1 else None})
    legacy = [{'method': r['method'], 'case': r['case'], 'metrics': r['metrics_at_observation_end'],
               'counters': r['counters_at_observation_end'],
               'matches_existing_metrics': r.get('legacy_replay_matches_existing_metrics'),
               'critic': r['critic']} for r in records if r['case'].get('rng_mode') == 'legacy_joint']
    result = {'status': 'diagnostics_complete_requires_review', 'trial_count': len(records),
              'protocol_sha256': sha(output / 'protocol.json'), 'randomness': groups,
              'legacy_replays': legacy,
              'period_critic_probes': phase, 'optimizer_updates': 0,
              'risk_candidate_selected': False, 'best_model_selection_changed': False,
              'next_step': 'Review late-state errors, finite-horizon sensitivity and incremental tail information before designing ONE risk-training candidate.',
              'limitations': ['No training efficacy claim.', 'One trained model per method; checkpoint updates differ.',
                              'Finite seed-grid variance is descriptive, not statistical significance.',
                              'Overlapping time windows and interacting intersections are correlated.',
                              'Finite-return coverage is not exact conditional calibration.',
                              'Critic uses executed neighbors; this is retrospective centralized diagnosis, not a new deployable observation.',
                              'Initial 3600-second metrics are kept separate from continuation outcomes.']}
    write(output / 'diagnosis.json', result)
    lines = ['# DisPPO 风险改进前置诊断', '',
             f'已完成 {len(records)} 条冻结模型轨迹；Actor/Critic 更新均为 0。',
             'best_model 的 ATT 选模规则未改变，没有自动选出或训练风险候选。', '',
             '|模型|交通种子|平均 ATT/s|平均完成数|未完成车辆时间/veh·s|末端待插入数|',
             '|---|---:|---:|---:|---:|---:|']
    for row in groups:
        att = row['metrics']['ATT'].get('mean')
        lines.append(f'|{row["method"]}|{row["traffic_seed"]}|{att:.3f}|' if att is not None else
                     f'|{row["method"]}|{row["traffic_seed"]}|无效|')
        lines[-1] += (f'{row["metrics"]["completed_vehicles"]["mean"]:.1f}|'
                      f'{row["mean_uncompleted_vehicle_seconds"]:.1f}|{row["mean_pending_at_end"]:.1f}|')
    lines += ['', '各随机性来源的主效应和交互项见 diagnosis.json；它们是本次固定种子网格的描述性分解。', '',
              '|模型|状态所在时段/s|均值预测 RMSE|均值偏差|分位数覆盖差（有限回报探针）|', '|---|---|---:|---:|---:|']
    for row in phase:
        gap = f'{row["mean_coverage_gap"]:.4f}' if row['mean_coverage_gap'] is not None else '不适用'
        lines.append(f'|{row["method"]}|{row["period_seconds"]}|{row["mean_rmse"]:.4f}|{row["mean_bias"]:+.4f}|{gap}|')
    lines += ['', '原随机数方式回放单独保存于 diagnosis.json 的 legacy_replays，',
              '有历史记录的相同模型/交通种子/策略种子会逐项核对原 3600 秒评测指标。',
              '时段汇总同时涵盖分离随机数和原方式回放；随机性方差分解只使用分离随机数网格。']
    lines += ['', '每条 trial JSON 还包含尾部信息与未来积压的相关性、控制均值/当前积压/时间后的偏相关。',
              '这些关联不能单独证明因果；不以它们自动选择风险系数。', '',
              '下一步：人工核对后半程误差、40/80 步视野敏感性和尾部增量信息，再决定风险目标或先修复分位数估计。',
              '有限回报不是条件分布真值；CVaR 数学自检通过不代表交通效果改善。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    return result
