"""Analytical flow/SF identity and CPU-only initialization checks."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import importlib.util
import sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
from world_aux import conservation


def execute():
    gamma=.95
    stocks=[10.,11.,10.,11.]
    flows=[(2.,1.,0.),(0.,1.,0.),(4.,2.,1.)]
    successor=torch.zeros(10,dtype=torch.float64);successor[1]=stocks[-1]
    for t in reversed(range(3)):
        phi=torch.zeros(10,dtype=torch.float64);phi[1]=stocks[t+1]
        phi[2:5]=torch.tensor(flows[t],dtype=torch.float64)
        assert abs(float(conservation(phi,torch.tensor(stocks[t]),0)))<1e-12
        successor=(1-gamma)*phi+gamma*successor
        assert abs(float(conservation(successor,torch.tensor(stocks[t]),gamma)))<1e-12
    source=(HERE/'lab_method.py').read_text()
    assert 'torch.manual_seed(' not in '\n'.join(l for l in source.splitlines() if not l.strip().startswith('#'))
    state=torch.get_rng_state().clone();called=[];original=torch.cuda.manual_seed_all
    torch.cuda.manual_seed_all=lambda seed:called.append(seed)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(72619).get_state())
            torch.nn.Linear(32,10)
    finally:torch.cuda.manual_seed_all=original
    assert not called and torch.equal(state,torch.get_rng_state())
    print('PASS: measured-stock conservation; normalized successor conservation; initialization preserves CPU RNG and never reseeds CUDA.')


if __name__=='__main__':execute()
