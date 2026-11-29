"""Predeclared proposal and ranking rules; diagnostics never prove causation."""
import math
import statistics
from pathlib import Path
from suite_common import read, write


def propose(rows):
    """One bounded adaptation, calibrated only on separate diagnostic traffic."""
    probes = [r['critic']['gradient_probe'] for r in rows]
    ratios = [r['quantile_to_mse_norm_ratio'] for r in probes if r.get('quantile_to_mse_norm_ratio') is not None]
    fractions = [r['residual_above_kappa_fraction'] for r in probes]
    median_ratio = statistics.median(ratios) if ratios else None
    fraction = statistics.median(fractions)
    evidence = {'median_quantile_to_hypothetical_mse_gradient_ratio':median_ratio,
                'median_residual_above_kappa_fraction':fraction,
                'interpretation':'Single-worker, trained-policy probes; heuristic calibration, not proof of cause.'}
    if median_ratio is not None and median_ratio < .25:
        factor = min(4., max(2., math.sqrt(1/max(median_ratio,1e-12))))
        return {'method':'disppo_candidate','adaptation':'value_loss_scale',
                'value_multiplier':factor,'huber_kappa':1.,'evidence':evidence,
                'reason':'Test the smaller QR gradient relative to the hypothetical MSE comparator. This alone does not establish weak value learning.'}
    if fraction > .75:
        medians = [r['critic']['pairwise_absolute_residual_median'] for r in rows]
        kappa = min(10., max(2., statistics.median(medians)))
        return {'method':'disppo_candidate','adaptation':'huber_scale',
                'value_multiplier':1.,'huber_kappa':kappa,'evidence':evidence,
                'reason':'Investigate Huber residual scale with one bounded kappa change.'}
    return {'method':None,'adaptation':'none','value_multiplier':1.,'huber_kappa':1.,
            'evidence':evidence,'reason':'Neither predefined diagnostic trigger fired; no speculative extra arm.'}


def group_trials(rows):
    """Give equal weight to traffic seeds, averaging policy repetitions inside each."""
    grouped = {}
    for row in rows: grouped.setdefault(row['traffic_seed'],[]).append(row)
    result = {}
    for seed, trials in grouped.items():
        result[seed] = {key:statistics.mean(r['metrics'][key] for r in trials)
                        for key in ('ATT','AWT','Queue Length','Trip Completion Rate','Speed','Trip Delay','completed_vehicles')}
        result[seed]['running_at_end'] = statistics.mean(r['counters']['running_at_end'] for r in trials)
        result[seed]['pending_at_end'] = statistics.mean(r['counters']['pending_at_end'] for r in trials)
    return result


def summarize(rows):
    seeds = group_trials(rows)
    result = {k:statistics.mean(r[k] for r in seeds.values()) for k in next(iter(seeds.values()))}
    count = max(1,math.ceil(.2*len(seeds)))
    result['worst20_ATT'] = statistics.mean(sorted((r['ATT'] for r in seeds.values()),reverse=True)[:count])
    result['traffic_seed_count'] = len(seeds)
    result['policy_repetitions'] = len(rows)//len(seeds)
    return result


def choose(arms):
    base = summarize(arms['baseline']); current = summarize(arms['disppo'])
    all_seeds = group_trials(arms['baseline']); ranked=[]
    for method in ('disppo','disppo_candidate'):
        if method not in arms: continue
        candidate = summarize(arms[method]); per_seed=group_trials(arms[method])
        if set(per_seed)!=set(all_seeds): raise ValueError('Ranking traffic seeds differ')
        gates = {
            'ATT_at_least_1_percent_better_than_baseline':candidate['ATT']<=base['ATT']*.99,
            'mean_completion_not_lower_than_baseline':candidate['completed_vehicles']>=base['completed_vehicles'],
            'each_seed_completion_within_2_percent':all(per_seed[s]['completed_vehicles']>=all_seeds[s]['completed_vehicles']*.98 for s in all_seeds),
            'queue_within_1_percent':candidate['Queue Length']<=base['Queue Length']*1.01,
            'worst20_ATT_within_2_percent':candidate['worst20_ATT']<=base['worst20_ATT']*1.02,
            'each_seed_ATT_within_10_percent':all(per_seed[s]['ATT']<=all_seeds[s]['ATT']*1.10 for s in all_seeds),
        }
        if method=='disppo_candidate':
            gates['ATT_at_least_1_percent_better_than_current_DisPPO']=candidate['ATT']<=current['ATT']*.99
            gates['completion_within_half_percent_of_current_DisPPO']=candidate['completed_vehicles']>=current['completed_vehicles']*.995
        ranked.append({'method':method,'metrics':candidate,'gates':gates,'eligible':all(gates.values())})
    ranked.sort(key=lambda r:(r['metrics']['ATT'],-r['metrics']['completed_vehicles']))
    eligible=[r for r in ranked if r['eligible']]
    return {'status':'promising_for_2500_confirmation' if eligible else 'no_supported_candidate',
            'recommended_method':eligible[0]['method'] if eligible else None,
            'best_observed_disppo':ranked[0]['method'],'ranked_disppo':ranked,
            'all_methods':{k:summarize(v) for k,v in arms.items()},
            'primary_endpoint':'best_att','training_seeds':[0],
            'limitations':'One training seed and short 400-update budget. This is screening, not proof of improvement at 2500 updates.'}


def repeat_report(study):
    root=Path(study)/'repeated_evaluation'; methods={}
    for method in ('baseline','disppo'):
        methods[method]=[read(p) for p in sorted((root/method).glob('trial_*.json'))]
    if not all(methods.values()): raise ValueError('Repeated evaluation is incomplete')
    paired={}
    for method,rows in methods.items():
        paired[method]={(r['traffic_seed'],r['policy_seed']):r for r in rows}
    if paired['baseline'].keys()!=paired['disppo'].keys(): raise ValueError('Unpaired repeated trials')
    rows=[];locations=[]
    for seed in sorted({s for s,_ in paired['baseline']}):
        keys=[k for k in paired['baseline'] if k[0]==seed]
        deltas=[paired['disppo'][k]['metrics']['ATT']-paired['baseline'][k]['metrics']['ATT'] for k in keys]
        rows.append({'traffic_seed':seed,'ATT_mean_difference':statistics.mean(deltas),
            'ATT_difference_population_std':statistics.pstdev(deltas),'worse_repetitions':sum(v>0 for v in deltas),
            'repetitions':len(keys),'completion_mean_difference':statistics.mean(
                paired['disppo'][k]['metrics']['completed_vehicles']-paired['baseline'][k]['metrics']['completed_vehicles'] for k in keys)})
        windows=len(paired['baseline'][keys[0]]['segments'])
        temporal=[]
        for i in range(windows):
            temporal.append({'start_second':i*300,'queue_mean_difference':statistics.mean(
                paired['disppo'][k]['segments'][i]['queue_mean']-paired['baseline'][k]['segments'][i]['queue_mean'] for k in keys),
                'arrivals_difference':statistics.mean(paired['disppo'][k]['segments'][i]['arrived']-
                                                     paired['baseline'][k]['segments'][i]['arrived'] for k in keys)})
        lanes=[]
        for lane,value in paired['baseline'][keys[0]]['lanes'].items():
            lanes.append({'lane':lane,'tls':value['tls'],'queue_mean_difference':statistics.mean(
                paired['disppo'][k]['lanes'][lane]['queue_mean']-paired['baseline'][k]['lanes'][lane]['queue_mean'] for k in keys)})
        lanes.sort(key=lambda r:r['queue_mean_difference'],reverse=True)
        locations.append({'traffic_seed':seed,'segments':temporal,
            'first_two_consecutive_higher_queue_start_second':next((temporal[i]['start_second'] for i in range(windows-1)
                if temporal[i]['queue_mean_difference']>0 and temporal[i+1]['queue_mean_difference']>0),None),
            'top_increased_queue_lanes':[r for r in lanes[:10] if r['queue_mean_difference']>0],
            'note':'Temporal and spatial associations; these do not establish a causal failure mechanism.'})
    write(root/'summary.json',{'methods':{k:summarize(v) for k,v in methods.items()},'paired_traffic_results':rows,
          'trajectory_localization':locations,
          'note':'Known evaluation seeds are development diagnostics; repeated trajectories do not replace independent training seeds.'})
    text=['# 已有最佳模型的重复评测','','ATT 差值为 DisPPO−基线；正数表示退步。','',
          '|交通种子|ATT 平均差值/s|差值标准差/s|退步次数|完成车辆平均差值|','|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'|{r["traffic_seed"]}|{r["ATT_mean_difference"]:.3f}|{r["ATT_difference_population_std"]:.3f}|{r["worse_repetitions"]}/{r["repetitions"]}|{r["completion_mean_difference"]:.2f}|')
    text += ['','## 轨迹定位（观察关联）','']
    for r in locations:
        lane=r['top_increased_queue_lanes'][0] if r['top_increased_queue_lanes'] else None
        text.append(f'- 种子 {r["traffic_seed"]}：连续两段排队更高的最早起点为 '
            f'{r["first_two_consecutive_higher_queue_start_second"]} 秒；最大排队增量车道为 '
            +(f'{lane["tls"]}/{lane["lane"]}（+{lane["queue_mean_difference"]:.3f} 辆）' if lane else '无')+'。')
    text += ['','每个 trial JSON 包含五分钟分段、各路口/车道、相位分配及服务间隔代理。',
             '多个重复都变差仅表示本次重复中可复现，不构成统计显著性证明。']
    (root/'report.md').write_text('\n'.join(text)+'\n')


def final_report(study, arms, protocol):
    study=Path(study); result=choose(arms)
    result['proposal']=read(study/'proposal.json')
    result['protocol_sha256']=__import__('suite_common').sha(study/'protocol.json')
    result['ranking_rules']={'mean_ATT_improvement':.01,'mean_completion_tolerance':0.,
        'per_seed_completion_tolerance':.02,'queue_tolerance':.01,'worst20_ATT_tolerance':.02,
        'per_seed_ATT_tolerance':.10,
        'candidate_vs_current_DisPPO_ATT_improvement':.01}
    write(study/'recommendation.json',result)
    text=['# DisPPO 400 轮筛选结论','',f'状态：{result["status"]}',
          f'建议进入 2500 轮确认的方案：{result["recommended_method"] or "暂无符合预设条件的方案"}',
          f'观察到 ATT 最低的 DisPPO 方案：{result["best_observed_disppo"]}（不自动代表通过门槛）','',
          '|方法|ATT/s↓|AWT/s↓|Queue↓|到达流率↑|最差20%种子ATT↓|','|---|---:|---:|---:|---:|---:|']
    for method,row in result['all_methods'].items():
        text.append(f'|{method}|{row["ATT"]:.3f}|{row["AWT"]:.3f}|{row["Queue Length"]:.4f}|{row["Trip Completion Rate"]:.5f}|{row["worst20_ATT"]:.3f}|')
    a=result['all_methods']['baseline'];b=result['all_methods']['scalar_td_lambda'];c=result['all_methods']['disppo']
    text += ['',f'A→B：仅改变 Critic 目标后，ATT 相对变化 {100*(b["ATT"]/a["ATT"]-1):+.2f}%。',
             f'B→C：完整分位数表示及损失组合的 ATT 相对变化 {100*(c["ATT"]/b["ATT"]-1):+.2f}%。',
             '上述读数只针对本次筛选，不能单独归因于某个分位数头或证明退化原因。',
             '已有模型的退化复现与定位见 [重复评测报告](repeated_evaluation/report.md)。']
    text += ['','## 候选通过条件','']
    for row in result['ranked_disppo']:
        text.append(f'- {row["method"]}：'+', '.join(f'{k}={v}' for k,v in row['gates'].items()))
    text += ['','推荐仅依据独立开发评测种子下相同 best_att 规则的结果；正式保留测试种子未使用。',
             '只有一个训练种子。400 轮筛选不能保证 2500 轮有效；需要同预算基线、完整 DisPPO 和候选确认。',
             '标量 TD(λ) 是解释收益来源的对照，不冒充 DisPPO 改进。',
             '诊断中的价值样本误差含回报噪声，梯度探针为单 Worker，不能单独证明退化原因。']
    (study/'report.md').write_text('\n'.join(text)+'\n')
    if result['recommended_method']:
        method=result['recommended_method']; case=study/'cases'/f'{method}_seed_0'
        config=read(case/'config.json'); config['max_episodes']=2500
        write(study/'handoff_2500.json',{'status':'proposal_only_not_started','method':method,
              'config':config,'experiment':read(case/'experiment.json'),
              'source_sha256':protocol['source_hashes'],
              'requires_test_local_adaptation':method=='disppo_candidate',
              'note':'Start a NEW 2500-update experiment from scratch, not resume the frozen 400-update run. No production integration has been performed.'})
    else:
        (study/'handoff_2500.json').unlink(missing_ok=True)
    print(f'[Recommendation] {result["recommended_method"] or "证据不足，暂无推荐"}; report={study/"report.md"}',flush=True)
    return result
