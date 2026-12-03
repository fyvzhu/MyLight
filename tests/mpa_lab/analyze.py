"""Read completed stages and compare traffic outcomes with the matched baseline."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
from common import HERE,read,write,sha


def numeric_means(records):
    keys=set().union(*(r.keys() for r in records)) if records else set()
    return {k:mean(r[k] for r in records if isinstance(r.get(k),(int,float))) for k in keys
            if any(isinstance(r.get(k),(int,float)) for r in records)}


def conditional_means(records):
    names=set().union(*(r.get('conditions',{}) for r in records)) if records else set()
    result={}
    for name in sorted(names):
        rows=[r['conditions'][name] for r in records if name in r.get('conditions',{})]
        total=sum(r['junction_decisions'] for r in rows)
        keys=set().union(*(r.keys() for r in rows))
        result[name]={'junction_decisions':total}
        for k in keys-{'junction_decisions'}:
            eligible=[r for r in rows if isinstance(r.get(k),(int,float)) and r['junction_decisions']>0]
            if eligible:result[name][k]=sum(r[k]*r['junction_decisions'] for r in eligible)/sum(r['junction_decisions'] for r in eligible)
    return result


def execute(study,until):
    p=read(study/'protocol.json');result=dict(until=until,smoke=p['smoke'],training_seed=p['seed'],cases={})
    folders={f.name:f for f in (study/'cases').iterdir()} if (study/'cases').exists() else {}
    if p['reference_study']:folders['unicorn']=Path(p['reference_study'])/'cases/unicorn'
    for name,folder in sorted(folders.items()):
        stage=folder/'stages'/str(until);marker=stage/'complete.json'
        if not marker.exists():continue
        complete=read(marker)
        for filename,digest in complete['checkpoint_hashes'].items():
            if sha(stage/filename)!=digest:raise ValueError('Stage changed: '+str(stage/filename))
        def validation(n):
            root=folder/'train/validation'/f'update_{n:08d}';metric=root/'data/metrics.json'
            if not metric.exists():return None
            m=read(metric);v=p['config']['validation']
            if m['seeds']!=v['seeds'] or m['policy_seed']!=v['policy_seed'] or m['max_steps']!=v['max_steps']:
                raise ValueError('Validation protocol differs: '+name)
            physical=[read(root/'traffic'/f'seed_{s}.json') for s in m['seeds']]
            if name=='unicorn' and p['reference_study']:
                replay=study/'baseline_diagnostics'/str(until)/'best_att'
                if (replay/'complete.json').exists() and read(replay/'complete.json')['best_update']==n:
                    marker=read(replay/'complete.json')
                    if marker['checkpoint_sha256']!=sha(stage/'best_att.pkl'):raise ValueError('Baseline replay checkpoint changed')
                    if read(replay/'data/metrics.json')['episodes']!=m['episodes']:raise ValueError('Baseline replay differs from original validation')
                    physical=[read(replay/'traffic'/f'seed_{s}.json') for s in m['seeds']]
            attention=[read(f) for f in sorted((root/'attention').glob('seed_*.json'))]
            return dict(metrics=m['aggregate'],episodes=m['episodes'],completed=mean(e['completed_vehicles'] for e in m['episodes']),
                worst20_ATT=mean(sorted(e['ATT'] for e in m['episodes'])[-max(1,math.ceil(len(m['episodes'])*.2)):]),
                traffic={k:mean(t[k] for t in physical) for k in ('all_unfinished_vehicle_seconds','pending_vehicle_seconds',
                    'outstanding','teleports','entry_tail_rate','switch_rate','max_continuous_wait_seconds')},
                physical=numeric_means([{k:v for k,v in t.items() if k.startswith('physical_')} for t in physical]),
                physical_episode_count=sum('physical_queue_vehicle_seconds' in t for t in physical),
                per_seed_traffic={str(s):t for s,t in zip(m['seeds'],physical)},
                attention=numeric_means(attention),attention_conditions=conditional_means(attention),
                per_seed_attention={str(t['traffic_seed']):t for t in attention})
        best=validation(complete['best_update']) if complete['best_update'] else None
        last=until-until%p['config']['validation']['interval']
        rows=[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines() if line]
        tail=[r for r in rows if max(0,until-50)<r['completed_updates']<=until]
        keys=set().union(*(r['mechanism'] for r in tail))
        mech={k:mean(r['mechanism'][k] for r in tail if isinstance(r['mechanism'].get(k),(int,float))) for k in keys
              if any(isinstance(r['mechanism'].get(k),(int,float)) for r in tail)}
        result['cases'][name]=dict(reused_reference=name=='unicorn' and bool(p['reference_study']),best_update=complete['best_update'],
            best=best,latest_validation_update=last,latest_validation=validation(last),last50_mechanism=mech,
            learning_curve={str(n):validation(n)['metrics']['ATT']['mean'] for n in range(p['config']['validation']['interval'],until+1,p['config']['validation']['interval'])
                            if (folder/'train/validation'/f'update_{n:08d}'/'data/metrics.json').exists()})
        result['cases'][name]['evaluations']={}
        result['cases'][name]['mechanism_curve']=[dict(update=r['completed_updates'],**r['mechanism']) for r in rows if r['completed_updates']<=until]
        eval_study=Path(p['reference_study']) if name=='unicorn' and p['reference_study'] else study
        for endpoint in ('best_att','final'):
            root=eval_study/'evaluations'/str(until)/name/endpoint
            if not (root/'complete.json').exists():continue
            m=read(root/'data/metrics.json');physical=[read(f) for f in (root/'traffic').glob('seed_*.json')]
            result['cases'][name]['evaluations'][endpoint]=dict(device=read(root/'complete.json')['device'],
                report=m,traffic={k:mean(t[k] for t in physical) for k in ('all_unfinished_vehicle_seconds',
                    'pending_vehicle_seconds','teleports')} if physical else {})
    baseline=result['cases'].get('unicorn',{}).get('best')
    for name,r in result['cases'].items():
        if not baseline or not r['best']:continue
        b=r['best'];pairs=[(e,z) for e,z in zip(b['episodes'],baseline['episodes'])]
        r['vs_unicorn']=dict(ATT_percent=(b['metrics']['ATT']['mean']/baseline['metrics']['ATT']['mean']-1)*100,
            completed_change=b['completed']-baseline['completed'],traffic_seed_wins=sum(e['ATT']<z['ATT'] for e,z in pairs),
            per_seed_ATT_deltas={str(e['seed']):e['ATT']-z['ATT'] for e,z in pairs})
    lines=['# MPA阶段对比','',
        '**Smoke仅验证代码，不能比较交通收益。**' if p['smoke'] else '**仅为开发验证结果：单训练种子、同一验证集选模，尚无独立优越性结论。**','',
        '|方案|best轮数|best ATT|最近验证ATT|相对Unicorn|完成量|入网等待车辆秒|总未完成车辆秒|teleport|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    for name,r in result['cases'].items():
        b=r['best'];last=r['latest_validation']
        if not b:continue
        t=b['traffic'];values=[r['best_update'],b['metrics']['ATT']['mean'],last['metrics']['ATT']['mean'] if last else None,
            r.get('vs_unicorn',{}).get('ATT_percent'),b['completed'],t['pending_vehicle_seconds'],t['all_unfinished_vehicle_seconds'],t['teleports']]
        lines.append('|'+name+'|'+'|'.join(map(fmt,values))+'|')
    lines+=['','相对Unicorn列单位为%；正数代表ATT更差。完成量及需求车辆秒、teleport不可由注意力图代替。',
        '先比较phase_pool与基线，再比较movement_attn、mpa的增量；若只完整MPA最好，还需看逐种子、阶段曲线和额外开销。',
        '注意力和关系偏置是观察性诊断；残差接近0或梯度长期接近0时，应先判断分支是否参与学习。']
    lines+=['','## 模块是否参与决策（最近50轮均值）','',
        '|方案|去MPA策略TV|去关系偏置策略TV|均匀注意力策略TV|MPA实际参数变化范数|残差相对范数|残差饱和比例|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in result['cases'].items():
        d=r['last50_mechanism']
        if 'policy_TV_no_mpa' not in d:continue
        keys=('policy_TV_no_mpa','policy_TV_no_relation_bias','policy_TV_uniform_attention',
            'mpa_parameter_update_norm','residual_relative_norm','residual_saturation_fraction')
        lines.append('|'+name+'|'+'|'.join(fmt(d.get(k)) for k in keys)+'|')
    lines+=['','TV取值0—1；同一ISR、同一状态下的计算干预，不是重新跑交通后的收益。初始零残差时TV=0是预期行为。',
        'report.json还保存逐轮机制曲线、逐种子交通/注意力以及按路口决策数加权的拥堵/切相条件统计；不同策略进入条件子集的频率不同，不能据此直接做因果比较。',
        '', '## 实际交通过程（best验证点，每个episode均值）','',
        '|方案|有记录的episode|进口道驶出车辆数（排除teleport）|排队车辆秒|黄灯路口秒|有队绿灯但无驶出路口秒|',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in result['cases'].items():
        if not r['best']:continue
        b=r['best'];d=b['physical']
        keys=('physical_approach_exits_excluding_teleport','physical_queue_vehicle_seconds',
            'physical_yellow_seconds','physical_queued_green_no_exit_seconds')
        lines.append('|'+name+'|'+str(b['physical_episode_count'])+'|'+'|'.join(fmt(d.get(k)) for k in keys)+'|')
    lines+=['','旧基线缺少新增物理字段时显示“—”，不补造数据；可用baseline_diagnostics.py做同检查点零更新回放，复用300轮模型。',
        '进口道驶出不是已验证的转向通行量；有队绿灯无驶出也可能来自启动、让行等原因，不能直接判为下游回溢。']
    if p.get('profile')=='traffic_v3':
        lines+=['','## 重构路径是否利用动态交通（最近50轮）','',
            '|方案|参数量|动态清零TV|动态置乱TV|只留描述量TV|只留聚合TV|相对RMS上限利用率|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name,r in result['cases'].items():
            d=r['last50_mechanism']
            if name=='unicorn':continue
            keys=('mpa_parameters','policy_TV_dynamic_zero','policy_TV_dynamic_permutation',
                'policy_TV_descriptors_only','policy_TV_contexts_only','rms_bound_utilization')
            lines.append('|'+name+'|'+'|'.join(fmt(d.get(k)) for k in keys)+'|')
        lines+=['','“只留描述量/只留聚合”TV越小，表示移除另一条路径后策略变化越小，不直接表示控制更好。',
            'traffic_pool不含闲置Q/K，因此参数更少；与traffic_attn的差异不能只解释为注意力效应。',
            'traffic_attn与traffic_attn_norm参数及初始值相同，仅改变残差映射；RMS约束限制特征能量，不限制动作概率。',
            '完整三组权重、10维交通描述量、动态输入干预、服务/等待/接收分组干预，以及真实车尾/剩余空间条件统计见原始JSON/NPZ。',
            '分组头均值仅为可视化投影，不能当成非线性融合的精确归因。所有验证种子的详细轨迹保留，不自动删除输出。']
    if any(r['evaluations'] for r in result['cases'].values()):
        lines+=['','## 另行评测','', '|方案|权重端点|设备|ATT|AWT|完成量|入网等待车辆秒|总未完成车辆秒|teleport|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for name,r in result['cases'].items():
            for endpoint,e in r['evaluations'].items():
                m=e['report'];t=e['traffic'];values=[m['aggregate']['ATT']['mean'],m['aggregate']['AWT']['mean'],
                    mean(x['completed_vehicles'] for x in m['episodes']),t.get('pending_vehicle_seconds'),
                    t.get('all_unfinished_vehicle_seconds'),t.get('teleports')]
                lines.append('|'+name+'|'+endpoint+'|'+e['device']+'|'+'|'.join(map(fmt,values))+'|')
    output=study/'reports'/str(until);write(output/'report.json',result)
    (output/'report.md').write_text('\n'.join(lines)+'\n');print(output/'report.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v2');parser.add_argument('--until',type=int,default=300)
    a=parser.parse_args();execute(a.study.resolve(),a.until)
