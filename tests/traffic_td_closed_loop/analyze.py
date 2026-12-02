"""Compare complete native 3600s episodes, including censored-demand costs."""
import argparse
import json
from pathlib import Path
import statistics as st
from common import HERE,old


def flatten(result):
    metrics=result['metrics'];traffic=result['traffic']
    return dict(ATT=metrics['ATT'],AWT=metrics['AWT'],AQL=metrics['AQL'],
        completed=traffic['completed'],pending_final=traffic['pending'],unfinished_final=traffic['inserted_unfinished'],
        outstanding_final=traffic['outstanding'],pending_seconds=traffic['pending_vehicle_seconds'],
        outstanding_seconds=traffic['outstanding_vehicle_seconds'],global_queue_seconds=traffic['global_queue_vehicle_seconds'],
        teleports=traffic['teleports'],intervention_tv=result['intervention']['tv_mean'],
        ood_feature_fraction=result['intervention']['feature_fraction_outside_training_range'])


def analyze(study):
    plan=json.loads((study/'plan.json').read_text());cal=json.loads((study/'calibration.json').read_text())
    results={};summary={}
    for method in plan['methods']:
        results[method]={seed:json.loads((study/'episodes'/method/f'traffic_{seed}'/'result.json').read_text()) for seed in plan['traffic_seeds']}
        rows=[flatten(r) for r in results[method].values()]
        summary[method]={k:dict(mean=st.mean(v),std=st.pstdev(v)) if v else None
            for k in rows[0] for v in [[r[k] for r in rows if r[k] is not None]]}
    baseline=results['unicorn'];comparisons={}
    b={k:v['mean'] for k,v in summary['unicorn'].items() if v is not None}
    for method in plan['methods']:
        if method=='unicorn':continue
        paired=[]
        for seed in plan['traffic_seeds']:
            base=flatten(baseline[seed]);r=flatten(results[method][seed])
            base_d=baseline[seed]['traffic'];new_d=results[method][seed]['traffic']
            assert base_d['departed']+base_d['pending']==new_d['departed']+new_d['pending'],'Demand accounting changed'
            paired.append(dict(seed=seed,ATT_delta=r['ATT']-base['ATT'],ATT_delta_percent=100*(r['ATT']/base['ATT']-1),
                completed_delta=r['completed']-base['completed'],pending_seconds_delta=r['pending_seconds']-base['pending_seconds'],
                outstanding_seconds_delta=r['outstanding_seconds']-base['outstanding_seconds'],teleports_delta=r['teleports']-base['teleports']))
        m={k:v['mean'] for k,v in summary[method].items() if v is not None}
        wins=sum(p['ATT_delta'] < -1 for p in paired)
        tests=dict(ATT_mean=m['ATT']<b['ATT'],ATT_seed_wins=wins>=3,
            completed=m['completed']>=b['completed']*.995,pending=m['pending_seconds']<=b['pending_seconds']*1.005,
            outstanding=m['outstanding_seconds']<=b['outstanding_seconds']*1.005,teleports=m['teleports']<=b['teleports'])
        comparisons[method]=dict(paired=paired,ATT_delta_percent=100*(m['ATT']/b['ATT']-1),ATT_seed_wins=wins,
            full_episode_metric_screen=bool(all(tests.values())),tests=tests,
            strict_training_guard_pass=cal['methods'][method]['strict_training_guard_pass'] if method in cal['methods'] else None,
            ATT_lower_than_geometry=m['ATT']<summary['geometry']['ATT']['mean'] if method not in ('geometry','pressure') else None)
    result=dict(plan=plan,summary=summary,comparisons=comparisons,episodes=results,
        interpretation='Nonzero interventions are diagnostic: all had failed the retained strict training teleport calibration.',
        limits=['Four development traffic seeds, one policy seed, one frozen training seed and one network; not a final statistical superiority claim.',
                'ATT/AWT include completed vehicles only; pending, outstanding, completion and teleport must be read together.',
                'Feature OOD is only a min/max support diagnostic, not an uncertainty guarantee.'])
    old.write(study/'report.json',result)
    lines=['# Frozen 3600-second closed-loop diagnostic','',result['interpretation'],'',
           '|Method|ATT|AWT|AQL|Completed|Pending vehicle s|Outstanding vehicle s|Teleports|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method,row in summary.items():
        values=[row[k]['mean'] for k in ['ATT','AWT','AQL','completed','pending_seconds','outstanding_seconds','teleports']]
        lines.append('|'+method+'|'+'|'.join(f'{v:.3f}' for v in values)+'|')
    (study/'report.md').write_text('\n'.join(lines)+'\n');print('[Report]',study/'report.md')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/closed_diagnostic_v1')
    args=p.parse_args();analyze(args.study.resolve())
