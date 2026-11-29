"""Frozen screening gates; no forced winner and no automatic long training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

METHODS = ('baseline','disppo','disppo_cost_aux')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['traffic_seed'], []).append(r)
    result = {}
    for seed, values in groups.items():
        result[seed] = {k:statistics.mean(v['metrics_at_observation_end'][k] for v in values)
                       for k in ('ATT','AWT','AQL','Queue Length','completed_vehicles')}
        result[seed]['unfinished'] = statistics.mean(v['counters_at_observation_end']['uncompleted_including_pending'] for v in values)
        result[seed]['pending'] = statistics.mean(v['counters_at_observation_end']['pending'] for v in values)
        result[seed]['unfinished_vehicle_seconds'] = statistics.mean(v['uncompleted_vehicle_seconds'] for v in values)
    return result


def aggregate(seeds):
    result = {k:statistics.mean(v[k] for v in seeds.values()) for k in next(iter(seeds.values()))}
    n = max(1, math.ceil(.2*len(seeds)))
    result['worst20_ATT'] = statistics.mean(sorted([v['ATT'] for v in seeds.values()], reverse=True)[:n])
    return result


def choose(per_seed):
    stats = {k:aggregate(v) for k,v in per_seed.items()}
    base, current, candidate = [stats[m] for m in METHODS]
    gates = {
        'ATT_1percent_better_than_baseline':candidate['ATT'] <= base['ATT']*.99,
        'ATT_1percent_better_than_full_DisPPO':candidate['ATT'] <= current['ATT']*.99,
        'mean_completion_not_lower_than_baseline':candidate['completed_vehicles'] >= base['completed_vehicles'],
        'mean_completion_within_half_percent_of_full_DisPPO':candidate['completed_vehicles'] >= current['completed_vehicles']*.995,
        'queue_within_1percent_of_baseline':candidate['Queue Length'] <= base['Queue Length']*1.01,
        'worst20_ATT_within_2percent_of_baseline':candidate['worst20_ATT'] <= base['worst20_ATT']*1.02,
        'each_seed_ATT_within_10percent_of_baseline':all(per_seed['disppo_cost_aux'][s]['ATT'] <= r['ATT']*1.10 for s,r in per_seed['baseline'].items()),
        'each_seed_completion_within_2percent_of_baseline':all(per_seed['disppo_cost_aux'][s]['completed_vehicles'] >= r['completed_vehicles']*.98 for s,r in per_seed['baseline'].items())}
    return {'status':'promising_for_next_screening' if all(gates.values()) else 'no_supported_improved_candidate',
            'recommended_method':'disppo_cost_aux' if all(gates.values()) else None,
            'gates':gates, 'aggregate':stats}


def analyze(study, until):
    study = Path(study)
    p = read(study/'protocol.json')
    folder = study/'stages'/str(until)
    per_seed, known, critics, validation, costs = {}, {}, {}, {}, {}
    for method in METHODS:
        rows = []
        for split, traffics, policies in [('screening',p['screen_seeds'],p['screen_policy_seeds']),
                                         ('known_failure',p['known_failure_seeds'],p['known_failure_policy_seeds'])]:
            selected = []
            checkpoint = study/'cases'/f'{method}_seed_0'/'stages'/str(until)/'endpoints/best_att.pkl'
            identity = hashlib.sha256(json.dumps({'protocol':sha(study/'protocol.json'), 'method':method,
                'until':until, 'checkpoint':sha(checkpoint), 'rng':'legacy_joint_per_episode'}, sort_keys=True).encode()).hexdigest()
            for t in traffics:
                for policy in policies:
                    path = folder/'probes'/method/f'{split}_{t}_{policy}.json'
                    r = read(path)
                    if (r['status']!='passed' or r['traffic_seed']!=t or r['policy_seed']!=policy
                            or r['method']!=method or r['split']!=split or r['identity']!=identity
                            or r['arrays_sha256']!=sha(path.with_suffix('.npz'))
                            or r['metrics_at_observation_end']['completed_vehicles']<=0
                            or r['metrics_at_observation_end']['ATT']<=0):
                        raise ValueError('Missing, invalid, or mismatched screening trajectory')
                    selected.append(r)
            if split=='screening':
                rows = selected
                per_seed[method] = grouped(rows)
            else:
                known[method] = grouped(selected)
        critics[method] = [{k:r[k] for k in ('traffic_seed','policy_seed','critic')} for r in rows]
        costs[method] = {'head_trained':method=='disppo_cost_aux',
            'horizons':{h:{k:statistics.mean(r['cost_prediction']['horizons'][h][k] for r in rows)
                          for k in ('rmse_log1p','rmse_vehicles','mean_prediction_bias_vehicles')}
                        for h in rows[0]['cost_prediction']['horizons']}}
        case = study/'cases'/f'{method}_seed_0'
        selection = read(case/'stages'/str(until)/'selection.json')
        validation[method] = {e:{'selected_update':record['update'],
            'aggregate':read(case/'stages'/str(until)/'evaluation/validation'/e/'data/metrics.json')['aggregate']}
            for e,record in selection['endpoints'].items()}
    result = {**choose(per_seed), 'completed_updates_per_arm':until, 'training_seeds':[0],
              'primary_endpoint':'best_att', 'per_traffic_seed':per_seed, 'known_failure_diagnostic_only':known,
              'validation_endpoints':validation, 'critic_diagnostics':critics, 'cost_prediction_diagnostics':costs,
              'limitations':['One training seed, short screening; no guarantee at 2500 updates.',
                 'Critic finite-horizon returns are samples from each model own policy, not true values.',
                 'Known failure seed is diagnostic only and excluded from ranking.',
                 'Auxiliary task changes Critic representation; Actor has no explicit risk objective.',
                 'Supervised prediction gains alone cannot establish traffic improvement.'],
              'long_training_started':False, 'final_test_seeds_used':False}
    # Atomic JSON; the experiment never edits root configuration or starts 2500 updates.
    temporary = folder/'report.json.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(folder/'report.json')
    lines = [f'# DisPPO 拥堵成本辅助任务：每组 {until} 轮', '',
        f'候选结论：{result["status"]}；推荐：{result["recommended_method"] or "暂无通过全部门槛的改进候选"}。',
        '模型统一以验证 ATT 选取 best_att；开发集仅用于筛选，已知退化种子不参与推荐。', '',
        '|方法|ATT/s↓|AWT/s↓|AQL↓|Queue Length↓|完成车辆↑|未完成↓|待插入↓|最差20% ATT↓|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in result['aggregate'].items():
        lines.append(f'|{m}|{v["ATT"]:.3f}|{v["AWT"]:.3f}|{v["AQL"]:.3f}|{v["Queue Length"]:.4f}|{v["completed_vehicles"]:.1f}|{v["unfinished"]:.1f}|{v["pending"]:.1f}|{v["worst20_ATT"]:.3f}|')
    lines += ['', '候选门槛：'] + [f'- {k}: {v}' for k,v in result['gates'].items()]
    lines += ['', '完整 final/best_att/best_queue 验证指标、逐交通种子结果及同策略 Critic 诊断见 report.json。',
              '成本任务系数和梯度诊断见 cases/disppo_cost_aux_seed_0/cost_losses.jsonl。',
              'Critic 各时段参考回报采用额外续跑补齐，不把尾部缺失当成零回报；仍有有限视野偏差。',
              '仅一个训练种子；100 轮不能证明长期收益，不自动合入正式代码或启动长训练。']
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Report] {folder / "report.md"}; {result["status"]}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--until', type=int, default=100)
    args = parser.parse_args()
    analyze(args.study, args.until)
