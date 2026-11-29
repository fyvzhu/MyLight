"""Train-only MaxPressure cost budget, frozen before any candidate PPO updates."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=json.loads(args.job.read_text())
    sys.path.insert(0,job['source'])
    os.nice(10)
    from evaluator_non_rl import Evaluator
    from run_paths import RunPaths
    from utils import set_env
    from long_trace import DemandTrace
    root=Path(job['output']);run=RunPaths(root/'workspace','evaluate','MaxPressure')
    run.data.mkdir(parents=True,exist_ok=True);run.simulation.mkdir(exist_ok=True)
    env=set_env(0,run,test=True,network='grid_network_5_5');env.max_test_step=job['seconds']
    evaluator=Evaluator(env,run);trace=DemandTrace(env);trace.install()
    rows=[]
    try:
        for i,seed in enumerate(job['seeds']):
            trace.clear()
            print(f'[Budget calibration] {i+1}/{len(job["seeds"])} traffic={seed}',flush=True)
            evaluator.evaluate(i,seed)
            rows.append({'traffic_seed':seed,'mean_outstanding_per_junction':sum(trace.costs)/(job['seconds']*env.tls_all_agent_space)})
            env.trip_data.clear();env.traffic_data.clear()
        budget=sum(r['mean_outstanding_per_junction'] for r in rows)/len(rows)
        if budget<=0:
            raise ValueError('Invalid cost budget')
        value={'status':'passed','reference':'MaxPressure on separate training calibration seeds',
               'seconds':job['seconds'],'rows':rows,'budget_per_junction':budget,
               'validation_or_screening_used':False}
        temporary=root/'budget.json.tmp';temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(root/'budget.json')
    finally:
        if env.simulator.isLoaded():env.simulator.close()
        trace.remove();shutil.rmtree(run.simulation,ignore_errors=True)
    print(f'[Budget calibration] frozen mean outstanding/junction={budget:.6g}',flush=True)


if __name__=='__main__':main()
