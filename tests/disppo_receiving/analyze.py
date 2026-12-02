"""Predeclared paired continuation gates, with frozen references labeled separately."""
import math
import statistics as st
from pathlib import Path
from common import digest,read,sha,verify,write


def execute(study,until,endpoints):
    p=verify(study);folder=study/'evaluations'/str(until);groups={}
    for name in [f'{m}/{e}'for m in p['methods']for e in endpoints]+['parent_disppo','frozen_unicorn']:
        rows=[]
        for s in p['development_seeds']:
            for policy in p['policy_seeds']:
                f=folder/name/f'{s}_{policy}'/'result.json'
                if not f.exists():raise ValueError('Incomplete evaluation: '+str(f))
                d=read(f)
                if sha(f.parent/'counters.npz')!=d['counters_sha256']:raise ValueError('Counter archive changed')
                rows.append(d['episode'])
        valid=all(r['completed_vehicles']>0 and r['ATT']is not None and r['ATT']>0 for r in rows)
        metrics=['ATT','AWT','AQL','Queue Length','completed_vehicles','B_seconds','pending_seconds','unfinished','teleports']
        means={k:st.mean(r[k]for r in rows)if all(r[k]is not None for r in rows)else None for k in metrics}
        byseed={s:{k:st.mean(r[k]for r in rows if r['seed']==s)if all(r[k]is not None for r in rows if r['seed']==s)else None for k in metrics}for s in p['development_seeds']}
        tail=st.mean(sorted([v['ATT']for v in byseed.values()],reverse=True)[:math.ceil(.2*len(byseed))])if valid else None
        groups[name]=dict(valid=valid,mean=means,by_traffic_seed=byseed,worst20_traffic_ATT=tail,episodes=rows)
    comparisons={}
    for endpoint in endpoints:
        base=groups[f'r0/{endpoint}'];comparisons[endpoint]={}
        for method in ['r1','r2']:
            candidate=groups[f'{method}/{endpoint}'];a,b=candidate['mean'],base['mean']
            gates=dict(valid=base['valid']and candidate['valid'],
                ATT_at_least_one_percent_better=a['ATT']<=.99*b['ATT'],
                full_demand_time_not_higher=a['B_seconds']<=b['B_seconds'],
                pending_time_not_higher=a['pending_seconds']<=b['pending_seconds'],
                completion_not_lower=a['completed_vehicles']>=b['completed_vehicles'])
            ref=groups['frozen_unicorn']['mean']
            reference=dict(ATT_better=a['ATT']<ref['ATT'],full_demand_not_higher=a['B_seconds']<=ref['B_seconds'],
                           pending_not_higher=a['pending_seconds']<=ref['pending_seconds'],completion_not_lower=a['completed_vehicles']>=ref['completed_vehicles'])
            comparisons[endpoint][method]=dict(gates_vs_r0=gates,passes_r0=all(gates.values()),
                frozen_unicorn_reference_checks=reference,passes_frozen_reference=all(reference.values()),
                paired_seed_deltas={s:{k:candidate['by_traffic_seed'][s][k]-base['by_traffic_seed'][s][k]
                    for k in ['ATT','B_seconds','pending_seconds','completed_vehicles']}for s in p['development_seeds']})
    primary=comparisons.get('best_att',{})
    supported=[]if p['smoke']else[m for m,d in primary.items()if d['passes_r0']and d['passes_frozen_reference']]
    result=dict(status='correctness_smoke_only'if p['smoke']else('promising_continuation_only'if supported else'no_supported_candidate'),
        identity=digest(p),branch_updates=until,parent_updates=2500,groups=groups,comparisons=comparisons,
        supported=supported,limits=p['limits'],performance_evidence=not p['smoke'],
        note='Passing is an exploratory gate, not statistical significance or equal-budget superiority over Unicorn.')
    dest=study/'reports'/str(until);write(dest/'report.json',result)
    lines=['# 接收与消散感知DisPPO：配对续训初筛','',f'状态：{result["status"]}；共同起点为原DisPPO第2500轮，新增{until}轮。',
        'Unicorn为冻结历史参照；正式保留种子未使用；best_att为主要端点，final为辅助端点。','',
        '|组别/端点|ATT/s↓|完成数↑|全需求时间/veh·s↓|入网等待/veh·s↓|最差20%交通种子ATT↓|',
        '|---|---:|---:|---:|---:|---:|']
    for name,g in groups.items():
        v=g['mean'];tail='null'if g['worst20_traffic_ATT']is None else f'{g["worst20_traffic_ATT"]:.3f}'
        lines.append(f'|{name}|{v["ATT"]:.3f}|{v["completed_vehicles"]:.1f}|{v["B_seconds"]:.1f}|{v["pending_seconds"]:.1f}|{tail}|')
    lines+=['','候选：'+str(supported),'','门槛：相对同端点R0，ATT至少改善1%，全需求时间/pending不增加、完成数不下降；另检查冻结Unicorn参照。',
        '门槛是开发筛选规则，不是统计显著性。五个交通种子的最差20%只有一个种子。',
        '若只有Critic误差改善而闭环交通门槛不通过，不继续增加训练预算。',
        '本实验是同一已训练父模型的续训分支；不能替代相同预算从头训练和独立训练种子。']
    (dest/'report.md').write_text('\n'.join(lines)+'\n');print('[Report]',dest/'report.md',flush=True);return result
