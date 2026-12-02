"""Finite-horizon phase-ranking evidence, not a trained policy or final ATT result."""
import argparse
import json
from pathlib import Path
import statistics as st


def analyze(output):
    output=Path(output);r=json.loads((output/'results.json').read_text());states=r['states'];summary={}
    methods=r['protocol']['methods']
    for horizon in r['protocol']['horizons']:
        groups={}
        for category in ['all','normal','high_queue','receiving_pressure_proxy']:
            selected=[x for x in states if category=='all' or x['category']==category]
            rows={m:[] for m in methods};spreads=[]
            for state in selected:
                costs=[b['costs'][str(horizon)]['regional_queue_vehicle_seconds'] for b in state['branches']]
                best=min(costs);span=max(costs)-best;spreads.append(span)
                for m in methods:
                    p=state[m];value=state['branches'][p]['costs'][str(horizon)]
                    rows[m].append(dict(regret=costs[p]-best,normalized=(costs[p]-best)/span if span>0 else None,
                        best_hit=costs[p]<=best+1.,**value))
            groups[category]=dict(states=len(selected),non_tied_states=sum(s>1 for s in spreads),
                methods={m:{**{k:st.mean([x[k] for x in vals if x[k] is not None]) if any(x[k] is not None for x in vals) else None
                    for k in vals[0]},'max_regret':max(x['regret'] for x in vals)} for m,vals in rows.items()} if selected else {})
        summary[str(horizon)]=groups
    report=dict(summary=summary,states=len(states),traffic_seeds=r['protocol']['traffic_seeds'],
        snapshot_clusters=len(r['restore_checks']),ppo_updates=0,offline_fit_steps=0,
        restore_checks=r['restore_checks'],frozen_weights_unchanged=r['frozen_weights_unchanged'],
        limits=['States are grouped by whole traffic trajectories; phases/TLS from one snapshot are not independent samples.',
                'Only first focal phase changes; every subsequent decision follows frozen baseline.',
                'Regional queue ranking does not establish network ATT improvement.',
                'No new predictor has been fitted or evaluated; this is a label/heuristic/headroom diagnosis.',
                'Receiving pressure is a proxy, not confirmed spillback; queue model is untuned and one-step.'])
    (output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    lines=['# Frozen phase-branch diagnosis','',f'States: {len(states)}; traffic seeds: {r["protocol"]["traffic_seeds"]}; PPO updates: 0; fitted heads: 0.',
        '', '|Horizon (s)|Selector|Queue regret (veh s)|Best-phase hit within1veh s|Normalized regret|Global queue (veh s)|Pending (veh s)|',
        '|---:|---|---:|---:|---:|---:|---:|']
    for h,groups in summary.items():
        for m,v in groups['all']['methods'].items():
            norm='N/A' if v['normalized'] is None else f'{v["normalized"]:.4f}'
            lines.append(f'|{h}|{m}|{v["regret"]:.2f}|{v["best_hit"]:.3f}|{norm}|{v["global_queue_vehicle_seconds"]:.1f}|{v["pending_vehicle_seconds"]:.1f}|')
    lines+=['',*report['limits']]
    (output/'report.md').write_text('\n'.join(lines)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();analyze(args.output)
