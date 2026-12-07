"""Send SIGINT only to a launcher created here, then verify exact continuation."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import HERE,ROOT,read,write
from check import checked,equal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/interrupt_v1')
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(HERE/'results'):raise ValueError('Use a fresh output directory inside results')
    out.mkdir(parents=True)
    def command(study):
        return [sys.executable,'-B','-u',str(HERE/'run.py'),'--study',str(study),
            '--methods','sable','--until','4','--device','cpu','--smoke']
    study=out/'interrupted';env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    log=out/'interrupt.log'
    with log.open('w') as stream:
        process=subprocess.Popen(command(study),cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                path=study/'cases/sable/progress.json'
                if path.exists() and read(path)['phase']=='sampling':break
                if process.poll() is not None:raise RuntimeError('Owned launcher exited before interrupt: '+log.read_text()[-2000:])
                time.sleep(.05)
            else:raise RuntimeError('Timed out waiting for own sampling phase')
            process.send_signal(signal.SIGINT)
            code=process.wait(timeout=180)
            if code!=130:raise RuntimeError(f'Expected graceful SIGINT130, got{code}')
        finally:
            if process.poll() is None:process.terminate();process.wait(timeout=180)
    committed=read(study/'cases/sable/committed.json')['round']
    if not 1<=committed<4:raise AssertionError('Interrupt failed to create an intermediate committed boundary')
    checked(command(study),out/'resume.log')
    checked(command(out/'continuous'),out/'continuous.log')
    import torch
    a=torch.load(study/'cases/sable/checkpoints/latest.pt',map_location='cpu',weights_only=False)
    b=torch.load(out/'continuous/cases/sable/checkpoints/latest.pt',map_location='cpu',weights_only=False)
    for key in ('learner','rng','worker_rng','validation_history'):equal(a[key],b[key],key)
    write(out/'checks.json',dict(interrupted_round=committed,exact_state_equal=True,
        scope='SIGINT only delivered to the launcher PID created by this script; user terminals untouched.'))
    print('[Interrupt check passed] '+str(out/'checks.json'),flush=True)


if __name__=='__main__':main()
