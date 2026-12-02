"""Post-hoc feasibility bounds from true branch labels; never select predictors."""
import argparse
import json
from pathlib import Path
import numpy as np
from offline import old,HERE


def audit(study,output):
    data=json.loads((study/'collected/results.json').read_text())
    rules=json.loads((HERE/'screening.json').read_text())
    states=[s for s in data['states'] if s['seed'] in rules['confirmation_seeds']]
    output=output.resolve()
    if not output.is_relative_to(HERE/'results') or output.exists():raise ValueError('Use a fresh audit output file')
    report=dict(interpretation='Future-label oracle diagnostics only, not an executable policy or predictor performance.',horizons={})
    for horizon in (15,30):
        choices={'pressure':[],'regional_oracle':[],'guarded_regional_oracle':[]};feasible=[]
        for s in states:
            rows=[b['costs'][str(horizon)] for b in s['branches']];base=rows[s['pressure']]
            candidate=[]
            for a,r in enumerate(rows):
                good=all(r[k]<=base[k]*1.005+1e-9 for k in ('pending_vehicle_seconds','all_unfinished_vehicle_seconds','global_queue_vehicle_seconds'))
                good &= all(r[k]>=base[k]*.995-1e-9 for k in ('network_completed','focal_discharge'))
                good &= r['teleports']<=base['teleports']+1e-9
                if good:candidate.append(a)
            assert s['pressure'] in candidate
            feasible.append(len(candidate))
            cost=np.asarray([r['regional_queue_vehicle_seconds'] for r in rows])
            choices['pressure'].append(s['pressure'])
            choices['regional_oracle'].append(int(np.argmin(cost)))
            choices['guarded_regional_oracle'].append(min(candidate,key=lambda a:(cost[a],a)))
        report['horizons'][str(horizon)]=dict(feasible_candidates_mean=float(np.mean(feasible)),
            summary={m:old.metric(states,np.asarray(a),horizon) for m,a in choices.items()})
    old.write(output,report)
    print('[Oracle audit]',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/mechanism_v1')
    p.add_argument('--output',type=Path,default=HERE/'results/offline_v1/oracle_audit.json')
    args=p.parse_args();audit(args.study,args.output)
