"""Independent B service study; reuse original launcher/resume/progress."""
import argparse
from pathlib import Path
from common import HERE,load_launcher

def execute(args):return load_launcher(args.study,'run_launcher.py').execute(args)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/service_v1')
    p.add_argument('--until',type=int,default=300);p.add_argument('--budget',type=int,default=2500)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS);p.add_argument('--local-check',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();a.methods=['b_service'];a.parallel=1
    try:execute(a)
    except ValueError as e:p.error(str(e))
    except KeyboardInterrupt:
        print('[Interrupted] 重复原命令，从最近committed完整检查点恢复。',flush=True);raise SystemExit(130)
if __name__=='__main__':main()
