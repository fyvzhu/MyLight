"""Send Ctrl+C only to a launcher created by this check, then verify resume."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import torch
from check import assert_same
from common import HERE,ROOT,read,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/interrupt_check')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(HERE/'results') or out.exists():raise ValueError('Use a new directory inside results')
    out.mkdir(parents=True)
    study=out/'resumed'
    def command(path,target):
        return [sys.executable,'-B','-u',str(HERE/'run.py'),'--study',str(path),
                '--methods','spectra','--until',str(target),'--device','cpu','--smoke']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (out/'interrupt.log').open('w') as log:
        process=subprocess.Popen(command(study,100),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+90
            marker=study/'cases/spectra/committed.json'
            while not marker.exists():
                if process.poll() is not None:raise RuntimeError('Owned launcher exited before first commit')
                if time.monotonic()>deadline:raise TimeoutError('First short round did not commit')
                time.sleep(.05)
            # This PID came from our Popen, never a user terminal or Ray service.
            process.send_signal(signal.SIGINT)
            process.wait(timeout=90)
            if process.returncode!=130:raise AssertionError(f'Expected Ctrl+C exit130, got{process.returncode}')
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT);process.wait(timeout=90)
    boundary=read(marker)['round'];target=boundary+1
    for name in ('resumed','continuous'):
        with (out/f'{name}.log').open('w') as log:
            subprocess.run(command(out/name,target),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    left=torch.load(study/'cases/spectra/checkpoints/latest.pt',map_location='cpu')
    right=torch.load(out/'continuous/cases/spectra/checkpoints/latest.pt',map_location='cpu')
    for key in ('learner','worker_rng','rng','counters'):assert_same(left[key],right[key],key)
    write(out/'checks.json',dict(interrupted_boundary=boundary,resumed_target=target,
                                owned_launcher_exit=130,exact_training_state_match=True))
    print(out/'checks.json',flush=True)


if __name__=='__main__':main()
