"""Reuse the audited DisPPO evaluator for this study's own best/final weights."""
import argparse
import importlib.util
from pathlib import Path
import sys
from common import HERE,ENGINE,read


def execute(study,until,methods,endpoint,device):
    p=read(study/'protocol.json')
    if not methods:
        folders=study/'cases'
        methods=['unicorn',*sorted(f.name for f in folders.iterdir() if f.name!='unicorn')] if folders.exists() else ['unicorn']
    sys.path.insert(0,str(ENGINE))
    spec=importlib.util.spec_from_file_location('mpa_shared_evaluate',ENGINE/'evaluate.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    if 'unicorn' in methods and p['reference_study']:
        original.execute(Path(p['reference_study']),until,['unicorn'],endpoint,device)
        methods=[m for m in methods if m!='unicorn']
    if methods:original.execute(study,until,methods,endpoint,device)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v2');parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--methods',nargs='+',type=str.lower)
    parser.add_argument('--endpoint',choices=['best_att','final'],default='best_att')
    parser.add_argument('--device',choices=['cpu','cuda'])
    a=parser.parse_args();execute(a.study.resolve(),a.until,a.methods,a.endpoint,a.device)
