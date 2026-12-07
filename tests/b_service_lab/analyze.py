"""Compare matched stages with existing Unicorn/old B; never train references."""
import argparse,math
from pathlib import Path
from common import HERE,read,write,protocol_fields

def paired(baseline,candidate):
    a={r['seed']:r for r in baseline};b={r['seed']:r for r in candidate}
    if len(a)!=len(baseline) or len(b)!=len(candidate) or a.keys()!=b.keys() or not a:raise ValueError('Require matching complete unique traffic seeds')
    rows=[]
    for seed in sorted(a):
        x,y=a[seed],b[seed]
        if any(r['completed_vehicles']<=0 or r['ATT'] is None or not math.isfinite(r['ATT']) or r['ATT']<=0 for r in (x,y)):
            raise ValueError('Invalid completed-trip ATT; do not silently drop seeds')
        rows.append(dict(seed=seed,reference_ATT=x['ATT'],candidate_ATT=y['ATT'],ATT_reduction=x['ATT']-y['ATT'],
            reference_completed=x['completed_vehicles'],candidate_completed=y['completed_vehicles']))
    return dict(seeds=rows,ATT_mean_reduction=sum(x['ATT_reduction'] for x in rows)/len(rows),
        improved=sum(x['ATT_reduction']>0 for x in rows),degraded=sum(x['ATT_reduction']<0 for x in rows),
        equal=sum(x['ATT_reduction']==0 for x in rows),
        mean_completion_change=sum(x['candidate_completed']-x['reference_completed'] for x in rows)/len(rows))

def result(study,method,until,endpoint):
    study=Path(study);stage=study/f'cases/{method}/stages/{until}'
    out=dict(method=method,stage=until,complete=False,evaluated=False)
    if not (stage/'complete.json').exists():return out
    out.update(complete=True,selection=read(stage/'complete.json'))
    folder=study/f'evaluations/{until}/{method}/{endpoint}'
    if (folder/'complete.json').exists():
        out.update(evaluated=True,evaluation_protocol=read(folder/'complete.json'),metrics=read(folder/'data/metrics.json'))
        out['traffic_diagnostics']=[read(f) for f in sorted((folder/'traffic').glob('seed_*.json'))]
    return out

def execute(study,until,endpoint='best_att'):
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Use new owned study')
    p=read(study/'protocol.json');reference=Path(p['reference']['study']);rp=read(reference/'protocol.json')
    candidate=result(study,'b_service',until,endpoint)
    refs=[] if p['smoke'] else [result(reference,m,until,endpoint) for m in ('unicorn','b')]
    comparisons={}
    for r in refs:
        if not r['evaluated'] or not candidate['evaluated']:continue
        if protocol_fields(p['config'])!=protocol_fields(rp['config']):raise ValueError('Baseline/candidate protocols differ')
        for key in ('device','seeds','policy_seed'):
            if r['evaluation_protocol'][key]!=candidate['evaluation_protocol'][key]:raise ValueError('Evaluation protocol mismatch: '+key)
        comparisons[r['method']]=paired(r['metrics']['episodes'],candidate['metrics']['episodes'])
    committed=read(study/'cases/b_service/progress.json').get('committed_updates',0) if (study/'cases/b_service/progress.json').exists() else 0
    file=study/'cases/b_service/training.jsonl'
    rows=[__import__('json').loads(x) for x in file.read_text().splitlines()] if file.exists() else []
    rows=[x for x in rows if x['completed_updates']<=min(until,committed)]
    report=dict(candidate=candidate,references=refs,paired=comparisons,
        training_updates=len(rows),recent_mechanism=[dict(update=r['completed_updates'],path=r['mechanism'].get('context_path'),
            workers=[w.get('service') for w in r['workers']]) for r in rows[-10:]],
        protocol=p,limits=['验证ATT参与选模，不能混作独立最终评测。','仅比较相同训练预算、相同种子/设备/策略随机数协议。',
            '无匹配参考阶段或评测时留空，不重训基线、不拿1500轮替代300轮。','单训练种子结果不能证明稳定泛化；有效放行估计是物理代理。'])
    folder=study/f'reports/{until}/{endpoint}';write(folder/'report.json',report)
    lines=['# 重构B训练与评测报告','','原B与Unicorn仅只读复用已有输出，不启动训练。','',
        '| 方案 | 预算 | 已完成 | 验证最佳ATT（选模用） | 最终评测ATT |','|---|---:|---|---:|---:|']
    for r in [*refs,candidate]:
        val=r.get('selection',{}).get('best_score');att=r.get('metrics',{}).get('aggregate',{}).get('ATT',{}).get('mean')
        lines.append(f"| {r['method']} | {until} | {r['complete']} | {val if val is not None else '缺失'} | {att if att is not None else '尚无匹配评测'} |")
    lines+=['',f'已提交且纳入分析的训练轮次：{len(rows)}。','',
        '最近10轮的到达/放行误差、分组偏差、可靠性、未完成量及残差幅度/梯度见JSON；完整数据保存在training.jsonl与traces。','']
    for name,c in comparisons.items():lines.append(f"相对{name}：平均ATT减少{c['ATT_mean_reduction']:.4f}秒；改善/持平/变差种子={c['improved']}/{c['equal']}/{c['degraded']}，平均完成量变化{c['mean_completion_change']:.2f}辆。")
    lines+=['','### 限制','']+['- '+s for s in report['limits']]
    (folder/'report.md').write_text('\n'.join(lines)+'\n');print(folder/'report.md')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,default=HERE/'results/service_v1')
    p.add_argument('--until',type=int,default=300);p.add_argument('--endpoint',choices=('best_att','final'),default='best_att')
    a=p.parse_args();execute(a.study,a.until,a.endpoint)
