"""Reuse the existing frozen evaluator launcher with this suite's paths/env."""
import argparse
import importlib.util
from pathlib import Path
import sys
from common import HERE,ENGINE,environment,read,write


def execute(study,until,methods=None,endpoint='best_att',device=None):
    spec=importlib.util.spec_from_file_location('traffic_suite_evaluation_engine',ENGINE/'evaluate.py')
    engine=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(ENGINE))
    try:spec.loader.exec_module(engine)
    finally:sys.path.remove(str(ENGINE))
    engine.environment=environment
    return engine.execute(study,until,methods,endpoint,device)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--methods',nargs='+',type=str.lower)
    parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--endpoint',choices=('best_att','final'),default='best_att')
    parser.add_argument('--device',choices=('cpu','cuda'))
    args=parser.parse_args();execute(args.study,args.until,args.methods,args.endpoint,args.device)
