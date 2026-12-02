"""Evaluate the SAME 15s-selected action at 30s, without refitting or reselecting."""
import argparse
import json
from pathlib import Path
import numpy as np
from offline import old,HERE,screen


def execute(study,fitted,output):
    data=json.loads((study/'collected/results.json').read_text())
    predictions=json.loads((fitted/'predictions.json').read_text())['15']
    original=json.loads((fitted/'report.json').read_text())
    rules=json.loads((HERE/'screening.json').read_text())
    if output.exists() or not output.resolve().is_relative_to(HERE/'results'):raise ValueError('Use a fresh result file')
    source={(s['seed'],s['time'],s['tls']):s for s in data['states']}
    states=[source[p['seed'],p['time'],p['tls']] for p in predictions]
    methods=list(predictions[0]['actions']);actions={m:np.asarray([p['actions'][m] for p in predictions]) for m in methods}
    groups={'all':np.arange(len(states))}
    groups.update({f'seed_{seed}':np.asarray([i for i,s in enumerate(states) if s['seed']==seed]) for seed in rules['confirmation_seeds']})
    groups.update({c:np.asarray([i for i,s in enumerate(states) if s['category']==c]) for c in ('normal','high_queue','receiving_pressure_proxy')})
    report={}
    for horizon in (15,30):
        summaries={g:{m:old.metric([states[i] for i in idx],a[idx],horizon) for m,a in actions.items()} for g,idx in groups.items()}
        if horizon==15:
            for group,rows in summaries.items():
                for method,values in rows.items():
                    for k,v in values.items():assert original['horizons']['15']['summary'][group][method][k]==v
        tests={m:screen(summaries['all'],{k:v for k,v in summaries.items() if k.startswith('seed_')},rules,m)
               for m in original['horizons']['15']['screening']}
        report[str(horizon)]=dict(summary=summaries,screening=tests)
    old.write(output,dict(interpretation='Fixed 15s-trained/selected actions evaluated at both horizons; no 30s reselection or fit.',
                          confirmation_states=len(states),horizons=report,ppo_updates=0,fit_steps=0))
    print('[Same action extension]',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/mechanism_v1')
    p.add_argument('--fitted',type=Path,default=HERE/'results/offline_v1')
    p.add_argument('--output',type=Path,default=HERE/'results/offline_v1/same_action_extension.json')
    args=p.parse_args();execute(args.study,args.fitted,args.output)
