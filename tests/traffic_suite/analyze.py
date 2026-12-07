"""Summarize committed checkpoints, native validation and mechanism diagnostics."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
from common import HERE,read,write


def numeric_leaves(value,prefix=''):
    result={}
    for key,item in value.items():
        name=f'{prefix}.{key}' if prefix else str(key)
        if isinstance(item,dict):result.update(numeric_leaves(item,name))
        elif isinstance(item,(int,float)) and not isinstance(item,bool) and math.isfinite(item):result[name]=item
    return result


def execute(study,until):
    study=Path(study).resolve();protocol=read(study/'protocol.json');cases={};warnings=[]
    for case in sorted((study/'cases').iterdir()):
        marker=case/'stages'/str(until)/'complete.json'
        if not marker.exists():continue
        stage=read(marker)
        rows=[json.loads(line) for line in (case/'training.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['completed_updates']<=until]
        tail=rows[-50:];numbers=[numeric_leaves(r['mechanism']) for r in tail]
        keys={k for r in numbers for k in r}
        item=dict(completed_updates=stage['completed_updates'],best_update=stage['best_update'],
            validation_ATT=stage['best_score'],last50_mechanism={k:mean([r[k] for r in numbers if k in r]) for k in sorted(keys)},
            updates_logged=len(rows),training_wall_seconds=sum(r['update_wall_seconds'] for r in rows),
            validation_history=[],evaluations={})
        history=case/'train/validation'
        for directory in sorted(history.glob('update_*')):
            number=int(directory.name.split('_')[-1])
            metrics=directory/'data/metrics.json'
            if number>until or not metrics.exists():continue
            data=read(metrics);episodes=data['episodes']
            traffic=[read(f) for f in sorted((directory/'traffic').glob('seed_*.json'))]
            physical={k:mean([r[k] for r in traffic]) for k in ('all_unfinished_vehicle_seconds',
                'pending_vehicle_seconds','outstanding','teleports','switch_rate')} if traffic else {}
            record=dict(update=number,metrics=data,traffic=physical)
            item['validation_history'].append(record)
            if number==item['best_update']:
                item.update(best_validation=record,completed=mean([e['completed_vehicles'] for e in episodes]),
                    worst20_ATT=mean(sorted([e['ATT'] for e in episodes if e['ATT'] is not None],reverse=True)[:max(1,math.ceil(len(episodes)*.2))]))
        for endpoint in ('best_att','final'):
            file=study/'evaluations'/str(until)/case.name/endpoint/'data/metrics.json'
            if file.exists():item['evaluations'][endpoint]=read(file)
        if case.name=='e' and not any(r['mechanism'].get('teacher_label_count',0)>0 for r in rows):
            warnings.append('E尚未出现超过门槛的有效教师标签，不能将其解释为已验证的教师监督收益。')
        if case.name=='e':
            item['committed_teacher_queries']=[dict(update=r['completed_updates'],worker=r['worker_order'][i],query=q)
                for r in rows for i,worker in enumerate(r['workers']) for q in worker.get('teacher_query_ids',[])]
            item['committed_teacher_simseconds']=sum(w['teacher_simseconds'] for r in rows for w in r['workers'])
        if case.name in ('b','c','a') and not any(r['mechanism'].get('context_path',{}).get('gradient_norm',0) for r in rows):
            warnings.append(f'{case.name}: 未记录到新增输入路径的非零梯度，请检查是否启用。')
        cases[case.name]=item
    if not cases:raise ValueError('No completed cases at requested --until')
    comparisons={};baseline=cases.get('unicorn',{})
    if baseline.get('validation_ATT'):
        reference={e['seed']:e for e in baseline['best_validation']['metrics']['episodes']}
        for name,item in cases.items():
            if not item.get('validation_ATT'):continue
            episodes=item['best_validation']['metrics']['episodes']
            comparisons[name]=dict(validation_ATT_percent=100*(item['validation_ATT']/baseline['validation_ATT']-1),
                paired_seed_ATT_delta={str(e['seed']):e['ATT']-reference[e['seed']]['ATT'] for e in episodes if e['seed'] in reference},
                completed_change=item['completed']-baseline['completed'])
    if protocol['smoke']:warnings.append('这是缩短的正确性检查；不能据此比较交通效果，短时无完成车辆也可能没有best_model。')
    warnings.append('验证种子用于选模，属于开发数据；单训练种子/最差20%验证种子不能证明泛化或统计显著性。')
    report=dict(until=until,smoke=protocol['smoke'],training_seed=protocol['seed'],cases=cases,comparisons=comparisons,warnings=warnings)
    output=study/'reports'/str(until);write(output/'report.json',report)
    lines=['# Unicorn A–F 开发筛选报告','',f'PPO更新：{until}；训练种子：{protocol["seed"]}；短测：{protocol["smoke"]}。','',
        '|方法|最佳轮次|验证ATT|完成车辆均值|最差20% ATT|未完成需求车辆秒|入网等待车辆秒|teleport|','|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    for name,item in cases.items():
        physical=item.get('best_validation',{}).get('traffic',{})
        lines.append('|'+ '|'.join([name,str(item['best_update']),fmt(item['validation_ATT']),fmt(item.get('completed')),fmt(item.get('worst20_ATT')),
            fmt(physical.get('all_unfinished_vehicle_seconds')),fmt(physical.get('pending_vehicle_seconds')),fmt(physical.get('teleports'))])+'|')
    lines+=['','请同时检查ATT、完成量、入网等待、未完成需求和teleport；完整逐轮、逐种子结果见report.json。','']
    lines+=['- '+message for message in warnings]
    (output/'report.md').write_text('\n'.join(lines)+'\n');print(output/'report.md',flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--until',type=int,default=300)
    args=parser.parse_args();execute(args.study,args.until)
