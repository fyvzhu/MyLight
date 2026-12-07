"""Canonical probability-sampling evaluation of this new case only."""
import argparse
from pathlib import Path
from common import HERE,load_launcher,environment

def execute(study,until,endpoint='best_att',device=None):
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Use new owned B service study')
    engine=load_launcher(study,'evaluation_launcher.py');engine.environment=environment
    return engine.execute(study,until,['b_service'],endpoint,device)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,default=HERE/'results/service_v1')
    p.add_argument('--until',type=int,default=300);p.add_argument('--endpoint',choices=('best_att','final'),default='best_att')
    p.add_argument('--device',choices=('cpu','cuda'));a=p.parse_args();execute(a.study,a.until,a.endpoint,a.device)
