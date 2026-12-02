"""Summarize frozen-stage validation and traffic/mechanism logs; never rank smoke runs."""
import argparse
import math
from pathlib import Path
from statistics import mean
from common import HERE,METHODS,read,write,sha


def execute(study,until):
    p=read(study/'protocol.json');result=dict(smoke=p['smoke'],until=until,methods={})
    for method in METHODS:
        folder=study/'cases'/method;reference=False
        if method=='unicorn' and p['reference_study'] and not folder.exists():
            folder=Path(p['reference_study'])/'cases/unicorn';reference=True
        stage=folder/'stages'/str(until);marker=stage/'complete.json'
        if not marker.exists():continue
        complete=read(marker)
        for name,digest in complete['checkpoint_hashes'].items():
            if sha(stage/name)!=digest:raise ValueError('Checkpoint changed: '+str(stage/name))
        last=until-until%p['config']['validation']['interval']
        metric_file=folder/'train/validation'/f'update_{last:08d}'/'data/metrics.json'
        metrics=read(metric_file) if metric_file.exists() else None
        if metrics:
            expected=p['config']['validation']
            if metrics['seeds']!=expected['seeds'] or metrics['max_steps']!=expected['max_steps'] or metrics['policy_seed']!=expected['policy_seed']:
                raise ValueError('Validation protocol mismatch: '+method)
        traffic_dir=metric_file.parent.parent/'traffic'
        traffic=[read(traffic_dir/f'seed_{seed}.json') for seed in metrics['seeds']] if metrics else []
        rows=[__import__('json').loads(line) for line in (folder/'training.jsonl').read_text().splitlines() if line]
        rows=[r for r in rows if max(0,until-50)<r['completed_updates']<=until]
        mechanism={}
        keys=set().union(*(r['mechanism'] for r in rows))
        for key in sorted(keys):
            vals=[r['mechanism'].get(key) for r in rows]
            vals=[float(v) for v in vals if isinstance(v,(float,int)) and math.isfinite(v)]
            if vals:mechanism[key]=max(vals) if key.endswith('_max') else mean(vals)
        episodes=metrics['episodes'] if metrics else []
        row=dict(reused_reference=reference,stage=str(stage),best_validation_ATT=complete['best_score'],
                 best_update=complete['best_update'],last_validation_update=last,
                 last_validation=metrics['aggregate'] if metrics else None,
                 last_validation_episodes=episodes,
                 completed_vehicles_mean=mean(e['completed_vehicles'] for e in episodes) if episodes else None,
                 traffic={k:mean(t[k] for t in traffic) for k in ('pending','outstanding','pending_vehicle_seconds',
                    'all_unfinished_vehicle_seconds','teleports','entry_tail_rate','switch_rate')} if traffic else {},
                 last_50_mechanism=mechanism)
        result['methods'][method]=row
    lines=['# 交通世界模型重构：阶段报告','',
        '**仅为代码正确性检查，不可据此比较交通性能。**' if p['smoke'] else
        '**这是开发集筛选，不能替代独立测试与多训练种子结论。**','',
        '|方案|最佳验证 ATT|最佳轮数|最近验证 ATT|完成车辆|入网等待车辆秒|全未完成车辆秒|teleport|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.3f}'
    for method,r in result['methods'].items():
        v=r['last_validation'];t=r['traffic']
        values=[r['best_validation_ATT'],r['best_update'],v['ATT']['mean'] if v else None,r['completed_vehicles_mean'],
                t.get('pending_vehicle_seconds'),t.get('all_unfinished_vehicle_seconds'),t.get('teleports')]
        lines.append('|'+method+('（复用）' if r['reused_reference'] else '')+'|'+'|'.join(map(fmt,values))+'|')
    lines+=['','预测头训练损失下降、守恒误差下降和梯度受限，只能说明机制运行情况；不能代替交通收益。',
            '优先同时检查 ATT、完成量、入网等待、全未完成需求和 teleport；收益若依赖把车辆挡在边界外，应淘汰该接入方式。',
            'critic_successor 的 TD 自举目标与单步真实目标不同，不能直接按二者的训练 MSE 大小排序。',
            '完整逐种子指标、尾部交通统计和最近50次机制日志汇总见 report.json。']
    output=study/'reports'/f'stage_{until}';write(output/'report.json',result)
    (output/'report.md').write_text('\n'.join(lines)+'\n');print(output/'report.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--until',type=int,default=300)
    a=parser.parse_args();execute(a.study.resolve(),a.until)
