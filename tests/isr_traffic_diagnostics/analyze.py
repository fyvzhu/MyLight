"""Paired development screening; never rank using loss or final holdout data."""
import argparse
import json
from pathlib import Path
from statistics import mean

from common import METHODS, case_dir, read_json, verify, write_json


def analyze(study,until):
    study = Path(study).resolve()
    protocol = verify(study)
    rows = []
    for seed in protocol['training_seeds']:
        for method in METHODS:
            case = case_dir(study,method,seed)
            stage = case/'stages'/str(until)
            if not (stage/'complete.json').exists():
                continue
            selection = read_json(stage/'selection.json')
            history = [r for r in selection['history'] if r['completed_updates']<=until and r['valid']]
            row = dict(method=method,training_seed=seed,budget=until,best_att=selection['best_score'],
                       best_update=selection['best_update'],
                       last_three_att=mean(r['score'] for r in history[-3:]) if history else None)
            for kind in ('traffic','representation'):
                path = stage/f'{kind}.json'
                if path.exists():
                    row[kind] = read_json(path)
            diagnostics = [json.loads(s) for s in (case/'mechanism.jsonl').read_text().splitlines()]
            diagnostics = [r for r in diagnostics if r['completed_updates']<=until]
            row['max_logged_aux_to_ppo_ratio'] = max((r['max_epoch_aux_to_ppo_gradient_ratio'] for r in diagnostics
                if 'max_epoch_aux_to_ppo_gradient_ratio' in r),default=None)
            rows.append(row)
    comparisons = []
    for row in rows:
        if row['method']=='baseline':
            continue
        baseline = next((v for v in rows if v['method']=='baseline' and v['training_seed']==row['training_seed']),None)
        comparison = dict(method=row['method'],training_seed=row['training_seed'],supported=False)
        if baseline is None or 'traffic' not in baseline or 'traffic' not in row:
            comparison['reason'] = 'missing_same_budget_baseline_or_traffic_evaluation'
        else:
            key = lambda v:(v['seed'],v['policy_seed'])
            old = {key(v):v for v in baseline['traffic']['episodes']}
            new = {key(v):v for v in row['traffic']['episodes']}
            if old.keys()!=new.keys():
                raise ValueError('Unpaired traffic/policy seeds')
            if any(v['completed_vehicles']<=0 or v['ATT'] is None for v in (*old.values(),*new.values())):
                comparison['reason'] = 'invalid_or_no_completed_trips'
            else:
                att_gain = 1-mean(v['ATT'] for v in new.values())/mean(v['ATT'] for v in old.values())
                completed_change = mean(v['completed_vehicles'] for v in new.values())/mean(v['completed_vehicles'] for v in old.values())-1
                per_seed = {str(s):1-mean(v['ATT'] for k,v in new.items() if k[0]==s)/
                            mean(v['ATT'] for k,v in old.items() if k[0]==s) for s in protocol['development_seeds']}
                comparison.update(att_gain=att_gain,completed_change=completed_change,per_seed_att_gain=per_seed,
                    paired_wins=sum(new[k]['ATT']<old[k]['ATT'] for k in old),paired_trials=len(old),
                    supported=not protocol['smoke'] and att_gain>=.01 and completed_change>=-.01 and min(per_seed.values())>=-.1,
                    reason='exploratory thresholds only: ATT +1%, completed >=-1%, worst traffic seed >=-10%')
        comparisons.append(comparison)
    candidates = [m for m in METHODS[1:] if {v['training_seed'] for v in comparisons if v['method']==m and v['supported']}==set(protocol['training_seeds'])]
    result = dict(budget=until,smoke=protocol['smoke'],rows=rows,comparisons=comparisons,
        recommendation='candidate_for_continuation' if candidates else 'no_supported_improved_candidate',candidates=candidates,
        evidence_limit='development screening; policy seeds are not independent training seeds; final holdout unused')
    folder = study/'reports'/f'stage_{until}'
    write_json(folder/'report.json',result)
    lines = ['# Traffic-grounded ISR screening','',f'Budget: {until}; correctness-only smoke: {protocol["smoke"]}.','',
        '| Arm | Seed | Best validation ATT | Best update | Dev ATT | Dev AWT | Dev AQL | Dev completed |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda x:'N/A' if x is None else f'{x:.3f}'
    for row in rows:
        agg = row.get('traffic',{}).get('aggregate',{})
        lines.append(f'| {row["method"]} | {row["training_seed"]} | {fmt(row["best_att"])} | {row["best_update"]} | '
            +' | '.join(fmt(agg.get(k,{}).get('mean')) for k in ('ATT','AWT','AQL','completed_vehicles'))+' |')
    lines += ['',f'Recommendation: {result["recommendation"]}; candidates: {candidates}.','',
        'Actor-only 2x2 screen: Free Nats / traffic TD. Critic, PPO, observation, reward and signal execution remain native.',
        'Read report.json for paired wins, worst-seed regression, per-epoch gradient cap logs and per-movement probes.',
        'No claimed final benefit: require multiple independent training seeds, sufficient budget and untouched test data.']
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Report] {folder}/report.md: {result["recommendation"]}',flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--until',type=int,required=True)
    args = parser.parse_args()
    analyze(args.study,args.until)
