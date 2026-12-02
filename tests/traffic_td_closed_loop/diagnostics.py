"""Describe spatial queues and switching after the frozen evaluation, no tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import HERE,SOURCE,old


def analyze(study):
    plan=json.loads((study/'plan.json').read_text())
    ids=list(json.loads((SOURCE/'source/maps/grid_network_5_5/grid_network_5_5_config.json').read_text()))
    blocks=[(0,60),(60,900),(900,1800),(1800,2700),(2700,3600)]
    report={}
    for method in plan['methods']:
        per_seed={};queues=[];switches=[]
        for seed in plan['traffic_seeds']:
            folder=study/'episodes'/method/f'traffic_{seed}'
            with np.load(folder/'trajectory.npz') as z:actions=z['actions'];seconds=z['seconds']
            q=seconds[:,6:31].sum(0);change=(np.diff(actions,axis=0)!=0)
            queues.append(q);switches.append(change.mean())
            per_seed[str(seed)]=dict(switch_fraction=float(change.mean()),
                scheduled_yellow_seconds=int(change.sum()*5),
                blocks={f'{start}_{end}':dict(queue_vehicle_seconds=float(seconds[start:end,6:31].sum()),
                    pending_vehicle_seconds=float(seconds[start:end,2].sum()),
                    teleports=int(seconds[start:end,5].sum())) for start,end in blocks})
        report[method]=dict(switch_fraction=float(np.mean(switches)),
            mean_queue_vehicle_seconds_by_tls={tls:float(v) for tls,v in zip(ids,np.mean(queues,axis=0))},per_seed=per_seed)
    baseline=report['unicorn']['mean_queue_vehicle_seconds_by_tls']
    for method,row in report.items():
        delta={tls:v-baseline[tls] for tls,v in row['mean_queue_vehicle_seconds_by_tls'].items()}
        row['largest_queue_increases']=sorted(delta.items(),key=lambda x:-x[1])[:5]
        row['largest_queue_decreases']=sorted(delta.items(),key=lambda x:x[1])[:5]
    old.write(study/'traffic_diagnostics.json',dict(methods=report,
        interpretation='Descriptive paired-trajectory diagnostics, not causal identification of a failure mechanism. Original model training snapshots were at900/1800/2700s.'))
    print('[Diagnostics]',study/'traffic_diagnostics.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/closed_diagnostic_v1')
    args=p.parse_args();analyze(args.study.resolve())
