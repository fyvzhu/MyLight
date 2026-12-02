"""Run registered frozen-controller episodes sequentially on one CPU thread."""
import argparse
import json
import subprocess
import sys
from common import HERE,ROOT,old


def run(study):
    plan=json.loads((study/'plan.json').read_text())
    for rel,h in plan['dependencies_sha256'].items():
        if old.sha(ROOT/rel)!=h:raise ValueError('Frozen evaluation implementation changed: '+rel)
    for method in plan['methods']:
        for seed in plan['traffic_seeds']:
            folder=study/'episodes'/method/f'traffic_{seed}'
            if (folder/'result.json').exists():
                print('[Already complete]',method,seed,flush=True);continue
            log=study/f'{method}_{seed}.log'
            print('[Start]',method,seed,flush=True)
            with log.open('w') as stream:
                r=subprocess.run([sys.executable,'-B','-u',str(HERE/'episode.py'),'--study',str(study),
                                  '--method',method,'--seed',str(seed)],stdout=stream,stderr=subprocess.STDOUT)
            if r.returncode:
                print('\n'.join(log.read_text().splitlines()[-24:]),flush=True)
                raise RuntimeError(f'{method}/{seed} failed, see {log}')
            result=json.loads((folder/'result.json').read_text())
            print('[Complete]',method,seed,'ATT',round(result['metrics']['ATT'],3),
                  'completed',result['traffic']['completed'],'teleports',result['traffic']['teleports'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=__import__('pathlib').Path,default=HERE/'results/closed_diagnostic_v1')
    args=p.parse_args();run(args.study.resolve())
