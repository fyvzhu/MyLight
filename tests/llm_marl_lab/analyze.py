"""Reuse bounded baseline analysis; expose offline budgets and mechanism limits."""
import argparse
from pathlib import Path
from common import METHODS,OFFLINE,read,write,shared_module


def execute(study,until,methods=None):
    base=shared_module('_llm_analysis','analyze.py');base.METHODS=METHODS
    report=base.execute(study,until,methods)
    report['warnings']=[x for x in report['warnings'] if 'DDFG/DMCG' not in x]
    report['warnings'] += [
        'Sable uses centralized execution. A gain may reflect joint-action conditioning and information access together.',
        'MAICC/DoF rounds count offline optimization, not fresh SUMO sampling; collection budget is reported separately.',
        'MOSDT/CGRPA/MAGPIE reuse native Unicorn modules with adapted recurrent PPO and recorded ISR noise. They do not prove a faithful reproduction of the original algorithms.',
        'Queue/blocked-service detector channels are proxies, not verified lane-level spillback.',
        'A fixed-road study cannot establish cross-road zero-shot generalization.']
    protocol=read(Path(study)/'protocol.json')
    for name,item in report['methods'].items():
        item['learning_mode']='offline' if name in OFFLINE else 'online'
        item['adaptation']=protocol['limitations']
        if name in OFFLINE:
            report['warnings'].append(name+': compare traffic results descriptively; equal-round baseline training budget is not matched.')
    out=Path(study)/'reports'/f'stage_{until}'
    write(out/'report.json',report)
    text=base._markdown(report).replace('# Traffic transfer stage report','# Traffic learning mechanisms report')
    text=text.replace('Gradient/native updates','Learner calls (not optimizer steps)')
    text+='\n## Budget semantics\n\n'
    for name,item in report['methods'].items():
        c=item['counters']
        text+=f'- {name}: {item["learning_mode"]}; offline data episodes={c.get("offline_dataset_episodes",0)}, collection SUMO-s={c.get("offline_collection_sumo_seconds",0)}.\n'
    text+='\nActual policy/critic optimizer steps and auxiliary losses are in learner.jsonl; one learner call may contain several optimizer steps.\n'
    (out/'report.md').write_text(text)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--until',type=int,required=True)
    parser.add_argument('--methods',nargs='+',choices=METHODS)
    args=parser.parse_args();execute(args.study,args.until,args.methods)
