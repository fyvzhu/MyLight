"""Compare matched budgets; a good auxiliary loss alone cannot win selection."""
import argparse
from pathlib import Path
from statistics import mean

from common import METHODS, case_dir, read_json, verify, write_json


def analyze(study, until):
    study = Path(study).resolve()
    protocol = verify(study)
    rows = []
    for seed in protocol['training_seeds']:
        for method in METHODS:
            case = case_dir(study, method, seed)
            stage = case/'stages'/str(until)
            if not (stage/'complete.json').exists():
                continue
            selected = read_json(stage/'selection.json')
            history = [r for r in selected['history'] if r['completed_updates'] <= until and r['valid']]
            scores = [r['score'] for r in history]
            auc = (sum((a['score']+b['score'])*.5*(b['completed_updates']-a['completed_updates'])
                       for a, b in zip(history, history[1:])) /
                   (history[-1]['completed_updates']-history[0]['completed_updates'])) if len(history)>1 else None
            row = dict(method=method, training_seed=seed, completed_updates=until,
                       best_att=selected['best_score'], best_update=selected['best_update'],
                       last_three_att=mean(scores[-3:]) if scores else None, validation_att_auc=auc)
            if (stage/'traffic.json').exists():
                row['development'] = read_json(stage/'traffic.json')
            if (stage/'representation.json').exists():
                row['representation'] = read_json(stage/'representation.json')
            import json
            diagnostics = [json.loads(line) for line in (case/'mechanism.jsonl').read_text().splitlines()]
            diagnostics = [r for r in diagnostics if r['completed_updates'] <= until and r['diagnostic_update']]
            if diagnostics:
                row['latest_diagnostics'] = diagnostics[-1]
                row['gradient_summary'] = {
                    'diagnosed_updates': len(diagnostics),
                    'max_aux_to_base_ratio': max((r['aux_to_base_gradient_ratio'] for r in diagnostics
                        if r.get('aux_to_base_gradient_ratio') is not None), default=None),
                    'opposed_gradient_fraction': mean([r['gradient_cosine'] < 0 for r in diagnostics
                        if r.get('gradient_cosine') is not None]) if any(
                        r.get('gradient_cosine') is not None for r in diagnostics) else None}
            rows.append(row)
    comparisons = []
    for row in rows:
        if row['method'] == 'baseline':
            continue
        baseline = next((b for b in rows if b['method']=='baseline' and b['training_seed']==row['training_seed']), None)
        result = dict(method=row['method'], training_seed=row['training_seed'], supported=False)
        if not baseline or 'development' not in row or 'development' not in baseline:
            result['reason'] = 'missing same-budget baseline/development probes'
        else:
            old, new = baseline['development'], row['development']
            key = lambda r: (r['seed'], r['policy_seed'])
            before, after = {key(r):r for r in old['episodes']}, {key(r):r for r in new['episodes']}
            if set(before) != set(after):
                raise ValueError('Unpaired development traffic/policy seeds')
            if any(r['completed_vehicles'] <= 0 for r in after.values()):
                result['reason'] = 'invalid/no completed trips'
            else:
                att_gain = 1-new['aggregate']['ATT']['mean']/old['aggregate']['ATT']['mean']
                flow_change = new['aggregate']['completed_vehicles']['mean']/old['aggregate']['completed_vehicles']['mean']-1
                per_seed = {}
                for traffic in protocol['development_seeds']:
                    a = mean(r['ATT'] for k, r in before.items() if k[0]==traffic)
                    b = mean(r['ATT'] for k, r in after.items() if k[0]==traffic)
                    per_seed[str(traffic)] = 1-b/a
                result.update(att_gain=att_gain, completed_change=flow_change,
                              per_traffic_seed_att_gain=per_seed,
                              paired_wins=sum(after[k]['ATT'] < before[k]['ATT'] for k in before),
                              paired_trials=len(before))
                # Exploratory advancement rules, fixed before training; not significance tests.
                result['supported'] = att_gain >= .01 and flow_change >= -.01 and min(per_seed.values()) >= -.10
                result['reason'] = ('candidate for continuation, not a proven final improvement' if result['supported']
                                    else 'does not pass exploratory ATT/throughput/worst-seed gates')
        comparisons.append(result)
    insights = []
    for row in rows:
        if row['method'] == 'baseline':
            continue
        baseline = next((b for b in rows if b['method']=='baseline' and b['training_seed']==row['training_seed']), None)
        if baseline is None:
            continue
        observations = []
        gradient = row.get('gradient_summary', {})
        ratio = gradient.get('max_aux_to_base_ratio')
        if ratio is not None and ratio > 1:
            observations.append('辅助 ISR 梯度曾超过原主任务梯度；固定初始权重可能随后失衡，需结合流量退化检查。')
        opposed = gradient.get('opposed_gradient_fraction')
        if opposed is not None and opposed > .5:
            observations.append('超过一半已诊断更新的辅助与主任务 ISR 梯度方向相反；这是干扰线索，尚不是性能退化的因果证明。')
        rep, old = row.get('representation'), baseline.get('representation')
        if rep and old:
            ours = rep['probes']['isr_mu']['rmse']
            previous = old['probes']['isr_mu']['rmse']
            controls = rep['probes']['phase_topology_only']['rmse']
            gains = [1-a/b if b > 0 else None for a,b in zip(ours,previous)]
            if not any(a < b for a,b in zip(ours,controls)):
                observations.append('ISR 在四个动态代理目标上均未超过相位+拓扑控制；暂缺学到额外动态信息的证据。')
            if rep['within_junction_phase_variance'] < 1e-10:
                observations.append('同路口同相位内表征变化极小；需要检查坍塌或静态捷径。')
            elif not any(g is not None and g > .01 for g in gains):
                observations.append('共用轨迹探针未显示超过基线 1% 的预测改善；可检查预测目标和梯度尺度，而非仅延长训练。')
            row['representation_rmse_gain_vs_baseline'] = gains
        if not observations:
            observations.append('未触发预设的明显诊断警报；仍以配对交通指标决定是否续训。')
        insights.append(dict(method=row['method'], training_seed=row['training_seed'], observations=observations))
    eligible = [r for r in comparisons if r['supported']]
    all_seeds = set(protocol['training_seeds'])
    eligible_methods = [m for m in METHODS[1:] if {r['training_seed'] for r in eligible if r['method']==m} == all_seeds]
    recommendation = (max(eligible_methods, key=lambda m: mean(r['att_gain'] for r in eligible if r['method']==m))
                      if eligible_methods and not protocol['smoke'] else 'no_supported_improved_candidate')
    result = dict(budget_updates=until, smoke=protocol['smoke'], rows=rows, comparisons=comparisons, insights=insights,
                  recommendation=recommendation,
                  evidence_limit='development screening only; no final holdout or statistical proof; one training seed cannot establish robustness')
    folder = study/'reports'/f'stage_{until}'
    write_json(folder/'report.json', result)
    lines = ['# ISR prediction screening', '', f'Budget per arm: {until} PPO updates. Smoke: {protocol["smoke"]}.', '',
             '| Method | Training seed | Best validation ATT | Best update | Last 3 validation ATT | Dev ATT | Dev completed |',
             '|---|---:|---:|---:|---:|---:|---:|']
    fmt = lambda x: 'N/A' if x is None else f'{x:.3f}'
    for row in rows:
        dev = row.get('development', {}).get('aggregate', {})
        lines.append(f'| {row["method"]} | {row["training_seed"]} | {fmt(row["best_att"])} | '
                     f'{row["best_update"]} | {fmt(row["last_three_att"])} | '
                     f'{fmt(dev.get("ATT",{}).get("mean"))} | {fmt(dev.get("completed_vehicles",{}).get("mean"))} |')
    lines += ['', f'Recommendation: **{recommendation}**.', '',
              'Fixed exploratory gates: ATT improves at least 1%; completed vehicles decline at most 1%; '
              'no traffic-seed mean ATT regresses more than 10%. These are continuation criteria, not statistical significance.', '',
              'Read report.json for paired traffic/policy results, gradient ratios/cosines, KL percentiles, '
              'whole-episode frozen-encoder probes and phase/topology controls. '
              'Check loss/gradient interference and representation shortcuts before extending a candidate.', '',
              'A benefit at this budget does not establish a benefit after 2500 updates. '
              'Final holdout seeds are not used for ranking. Multiple independent training seeds are required for a thesis-level claim.']
    lines += ['', '## 配对交通结果', '', '| Method | Seed | ATT gain | Completed change | Paired wins |',
              '|---|---:|---:|---:|---:|']
    for row in comparisons:
        lines.append(f'| {row["method"]} | {row["training_seed"]} | '
                     f'{fmt(100*row["att_gain"]) + "%" if "att_gain" in row else "N/A"} | '
                     f'{fmt(100*row["completed_change"]) + "%" if "completed_change" in row else "N/A"} | '
                     f'{row.get("paired_wins", "N/A")}/{row.get("paired_trials", "N/A")} |')
    lines += ['', '## 表征与梯度诊断', '',
              '| Method | Seed | 15s stopped RMSE | 60s stopped RMSE | 15s occupancy RMSE | 60s occupancy RMSE | Max aux/base grad |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        rep = row.get('representation', {})
        errors = rep.get('probes', {}).get('isr_mu', {}).get('rmse', [None]*4)
        ratio = row.get('gradient_summary', {}).get('max_aux_to_base_ratio')
        lines.append(f'| {row["method"]} | {row["training_seed"]} | '
                     + ' | '.join(fmt(e) for e in errors) + f' | {fmt(ratio)} |')
    lines += ['', '探针的 stopped / occupancy 是归一化 movement 检测器代理，不等于 AQL；'
              '比较时须同时查看 report.json 中的 phase_topology_only 和 raw_observation_phase_topology 控制。', '']
    for item in insights:
        lines.append(f'### {item["method"]}, seed {item["training_seed"]}')
        lines.append('')
        lines += [f'- {observation}' for observation in item['observations']]
        lines.append('')
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Report] {folder/"report.md"}; recommendation={recommendation}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--until', type=int, required=True)
    args = parser.parse_args()
    analyze(args.study, args.until)
