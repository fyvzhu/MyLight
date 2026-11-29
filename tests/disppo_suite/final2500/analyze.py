"""Six-arm, frozen-rule comparison; only independent candidates may win."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(study,until):
    study=Path(study);p=read(study/'protocol.json');root=study/'stages'/str(until)
    # Reuse the exact previously frozen ATT/completion gates; do not loosen after seeing results.
    spec=importlib.util.spec_from_file_location('_long_previous_gates',study/'source/long_gates.py')
    gates_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(gates_module)
    groups={};known={};values={};endpoints={};trials={}
    for method in p['methods']:
        selected=read(study/'cases'/f'{method}_seed_0'/'stages'/str(until)/'selection.json')
        if selected['completed_updates']!=until:raise ValueError('Incomplete training arm')
        weights=study/'cases'/f'{method}_seed_0'/'stages'/str(until)/'endpoints/best_att.pkl'
        identity=hashlib.sha256(json.dumps({'protocol':sha(study/'protocol.json'),'method':method,
             'until':until,'checkpoint':sha(weights),'rng':'legacy_joint_per_episode'},sort_keys=True).encode()).hexdigest()
        sets={}
        for split,seeds,policies in [('screening',p['screen_seeds'],p['screen_policy_seeds']),
                                     ('known_failure',p['known_failure_seeds'],p['known_failure_policy_seeds'])]:
            rows=[]
            for traffic in seeds:
                for policy in policies:
                    path=root/'probes'/method/f'{split}_{traffic}_{policy}.json';r=read(path)
                    if (r['status']!='passed' or r['identity']!=identity or r['method']!=method
                        or r['traffic_seed']!=traffic or r['policy_seed']!=policy or r['optimizer_updates']!=0
                        or sha(path.with_suffix('.npz'))!=r['arrays_sha256']
                        or r['metrics_at_observation_end']['completed_vehicles']<=0
                        or r['metrics_at_observation_end']['ATT']<=0):
                        raise ValueError('Invalid/mismatched development evaluation')
                    rows.append(r)
            sets[split]=rows
        groups[method]=gates_module.grouped(sets['screening'])
        known[method]=gates_module.grouped(sets['known_failure'])
        trials[method]=[{'traffic_seed':r['traffic_seed'],'policy_seed':r['policy_seed'],
                        'metrics':r['metrics_at_observation_end']} for r in sets['screening']]
        values[method]={str(h):{period:{key:statistics.mean(
            (r['critic']['horizons'][str(h)]['all'] if period=='all'
             else r['critic']['horizons'][str(h)]['periods'][period])[key] for r in sets['screening'])
            for key in ('rmse','mean_bias','explained_variance')}
            for period in (['all','0_600'] if p['smoke'] else ['all','0_1200','1200_2400','2400_3600'])}
            for h in ([2,4] if p['smoke'] else [40,80])}
        endpoints[method]={}
        for e,item in selected['endpoints'].items():
            path=study/'cases'/f'{method}_seed_0'/'stages'/str(until)/'evaluation/validation'/e/'data/metrics.json'
            endpoints[method][e]={'selected_update':item['update'],'aggregate':read(path)['aggregate']}
    ranked=[]
    for method in p['candidates']:
        result=gates_module.choose({'baseline':groups['baseline'],'disppo':groups['disppo'],
                                    'disppo_cost_aux':groups[method]})
        ranked.append({'method':method,'eligible':result['recommended_method'] is not None,
                       'gates':result['gates'],'metrics':result['aggregate']['disppo_cost_aux']})
    ranked.sort(key=lambda r:r['metrics']['ATT'])
    eligible=[r for r in ranked if r['eligible']]
    result={'status':'candidate_requires_independent_training_seed_confirmation' if eligible else 'no_supported_improved_candidate',
            'recommended_method':eligible[0]['method'] if eligible else None,'completed_updates_per_arm':until,
            'training_seeds':p['training_seeds'],'primary_endpoint':'best_att','ranked_candidates':ranked,
            'aggregate':{m:gates_module.aggregate(v) for m,v in groups.items()},'per_traffic_seed':groups,
            'known_failure_diagnostic_only':known,'critic_diagnostics':values,'validation_endpoints':endpoints,
            'individual_trials':trials,'final_test_seeds_used':False,
            'next_step':'Confirm winner with an independent training seed and controls; then locked held-out test.' if eligible
                        else 'Stop this four-candidate optimization budget; no forced winner.',
            'limitations':['One training seed; 15 policy evaluations do not constitute 15 independent trainings.',
                          'Value errors refer to each policy own visited states and finite future returns.',
                          'Worst20 ATT averages policy repetitions per traffic seed; individual trials are also retained.',
                          'Cost-constrained variant changes Actor objective; it is not only a Critic modification.']}
    root.mkdir(parents=True,exist_ok=True)
    temporary=root/'report.json.tmp';temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(root/'report.json')
    lines=[f'# Unicorn / DisPPO 六组同预算对照：每组 {until} 轮','',
        f'结论：{result["status"]}',f'候选建议：{result["recommended_method"] or "暂无通过全部门槛的改进候选"}',
        '四个候选分别与基线和完整 DisPPO 比较；已知退化种子不参与排名。','',
        '|方法|ATT/s↓|AWT/s↓|Queue↓|完成车辆↑|未完成↓|待插入↓|最差20%种子ATT↓|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in result['aggregate'].items():
        lines.append(f'|{m}|{v["ATT"]:.3f}|{v["AWT"]:.3f}|{v["Queue Length"]:.4f}|{v["completed_vehicles"]:.1f}|{v["unfinished"]:.1f}|{v["pending"]:.1f}|{v["worst20_ATT"]:.3f}|')
    lines+=['','候选门槛：']
    for r in ranked:
        lines.append(f'- {r["method"]}: eligible={r["eligible"]}; '+', '.join(f'{k}={v}' for k,v in r['gates'].items()))
    lines+=['','逐种子/逐策略重复、分时段价值误差和三个选模端点见 report.json。',
            '仍需独立训练种子确认；本次不自动使用最终保留测试集，不自动合入正式代码。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Recommendation] {result["recommended_method"] or "暂无通过门槛的候选"}; {root/"report.md"}',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True);parser.add_argument('--until',type=int,default=2500)
    args=parser.parse_args();analyze(args.study,args.until)
