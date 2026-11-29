"""Read-only A/C reuse plus the new B control; reports are written only here."""
import argparse
import csv
from pathlib import Path
from common import DEFAULT_OUTPUT, ENDPOINTS, METHODS, read, sha, stage_input, write

METRICS=('ATT','AWT','AQL','Queue Length','Speed','Intersection Delay','Trip Completion Rate','Trip Delay')


def case_path(study, protocol, method):
    return (Path(study)/protocol['case'] if method=='scalar_td_lambda' else
            Path(protocol['reference'])/'cases'/f'{method}_seed_{protocol["training_seed"]}')


def analyze(study, stage=200):
    study=Path(study); p=read(study/'protocol.json')
    rows=[]; missing=[]; provenance=[]; histories={}
    for method in METHODS:
        case=case_path(study,p,method); target=case/'stages'/str(stage)
        if not (target/'selection.json').exists():
            missing.append({'method':method,'reason':'stage not available','stage':stage}); continue
        selection=read(target/'selection.json')
        histories[method]=selection['history']
        for endpoint in ENDPOINTS:
            inputs=stage_input(case,stage,endpoint)
            if inputs is None:
                missing.append({'method':method,'endpoint':endpoint,'reason':'no eligible checkpoint'}); continue
            weights,report,update=inputs
            if not report.exists():
                missing.append({'method':method,'endpoint':endpoint,'reason':'evaluation unavailable'}); continue
            data=read(report)
            if [r['seed'] for r in data['episodes']]!=p['base_config']['validation']['seeds']:
                raise ValueError('Validation traffic seeds differ')
            if data['comparison']['seconds']!=p['base_config']['validation']['max_steps']:
                raise ValueError('Validation simulation duration differs')
            rows.append({'method':method,'training_seed':p['training_seed'],'endpoint':endpoint,
                         'selected_update':update,**{k:data['aggregate'][k]['mean'] for k in METRICS}})
            provenance.append({'method':method,'endpoint':endpoint,'model':str(weights),
                               'model_sha256':sha(weights),'report':str(report),'report_sha256':sha(report)})
    paired=[]
    for row in rows:
        for reference in ('baseline','scalar_td_lambda'):
            if row['method']==reference: continue
            base=next((r for r in rows if r['method']==reference and r['endpoint']==row['endpoint']),None)
            if base:
                paired.append({'method':row['method'],'reference':reference,'endpoint':row['endpoint'],
                   'percent_change':{k:100*(row[k]/base[k]-1) if base[k] and row[k] is not None else None for k in METRICS}})
    out=study/'reports'/f'stage_{stage}'/'validation'; out.mkdir(parents=True,exist_ok=True)
    text=[f'# A/B/C 同预算对照，第 {stage}/{p["updates"]} 轮','',
          'A/C 只读取原实验，B 为标量 TD(λ)+MSE。仅一个训练种子；本表为开发验证集结果。',
          'final 为主结果；best_att/best_queue 必须按相同规则比较。到达流率单位为辆/秒。','']
    for endpoint in ENDPOINTS:
        text += [f'## {endpoint}','','| 方法 | 选中轮次 | ATT↓ | AWT↓ | Queue Length↓ | 到达流率↑ |',
                 '|---|---:|---:|---:|---:|---:|']
        for method in METHODS:
            row=next((r for r in rows if r['method']==method and r['endpoint']==endpoint),None)
            if row is None:
                text.append(f'| {method} | — | — | — | — | — |'); continue
            values=['—' if row[k] is None else f'{row[k]:.4f}' for k in ('ATT','AWT','Queue Length','Trip Completion Rate')]
            text.append(f'| {method} | {row["selected_update"]} | '+' | '.join(values)+' |')
        text.append('')
    text += ['A→B 检查 Critic 目标变化；B→C 检查分位数表示和对应损失组成的整体变化。',
             'B→C 不能进一步单独归因于分位数头或 Quantile Huber。缺失模型/阶段不会按零计。']
    (out/'report.md').write_text('\n'.join(text)+'\n')
    write(out/'summary.json',{'stage':stage,'training_seed':p['training_seed'],'runs':rows,
          'paired_percent_changes':paired,'validation_histories':histories,'missing':missing,
          'reused_input_provenance':provenance,'heldout_test_evaluated':False})
    if rows:
        with (out/'metrics.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Report:',out/'report.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--until',type=int,default=200)
    args=parser.parse_args(); analyze(args.output,args.until)
