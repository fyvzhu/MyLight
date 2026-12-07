"""Summarize actual completed diagnostics; never launch training/simulation."""
import json
from pathlib import Path
import numpy as np
from probe_common import HERE,SOURCE,CHECKPOINT,WEIGHT_SHA,sha,write

def summarize():
    root=HERE/'results'
    b=json.loads((root/'b_analysis_v1/report.json').read_text())
    math=json.loads((root/'math.json').read_text())
    risk=json.loads((root/'risk_v1/results.json').read_text())
    output=root/'summary_v1'
    if output.exists():raise ValueError('Do not overwrite completed evidence')
    rows=[]
    for h in ('60','120'):
        results=[s['analysis'][h] for s in risk['states']]
        baseline=np.array([r['test_baseline_mean'] for r in results])
        selected=np.array([r['test_selected_mean'] for r in results]);delta=baseline-selected
        ties=[int(np.isclose(r['train_scores'],min(r['train_scores']),rtol=1e-12,atol=1e-8).sum()) for r in results]
        rows.append(dict(horizon=int(h),baseline_mean=float(baseline.mean()),selected_mean=float(selected.mean()),
            mean_reduction=float(delta.mean()),relative_reduction=float(delta.sum()/baseline.sum()),
            improved=int((delta>1e-8).sum()),equal=int((abs(delta)<=1e-8).sum()),degraded=int((delta< -1e-8).sum()),
            all_candidates_tied=sum(t==len(s['legal_phases']) for t,s in zip(ties,risk['states'])),
            states=len(results),ties=ties))
    matches=[]
    for seed in risk['protocol']['seeds']:
        parent=json.loads((root/f'risk_v1/seed_{seed}/parent.json').read_text())
        with np.load(root/f'b_v1/seed_{seed}.npz') as data:
            matches.append(dict(seed=seed,actions_equal=bool(np.array_equal(parent['actions'],data['actions'])),
                per_second_global_cost_equal=bool(np.array_equal(np.asarray(parent['seconds'])[:,3],data['global_cost_seconds']))))
    manifest=json.loads((SOURCE.parent/'manifest.json').read_text())['source_hashes']
    hashes_ok=all(sha(SOURCE/f)==v for f,v in manifest.items())
    assert hashes_ok and sha(CHECKPOINT)==WEIGHT_SHA
    assert len(risk['restore_checks'])==12 and all(all(x[k] for k in ('repeat_exact','uninterrupted_exact')) for x in risk['restore_checks'])
    assert all(x['actions_equal'] and x['per_second_global_cost_equal'] for x in matches)
    summary=dict(b=b,risk_short_branches=rows,risk_math=math,
        checks=dict(source_hashes_unchanged=hashes_ok,checkpoint_unchanged=True,paired_replay_states=12,
            baseline_cross_collection_matches=matches,ppo_updates=0,risk_policy_fit_steps=0,
            b_supervised_fits='Fixed ridge probes only, whole seed LOSO; not policy training'),
        current_code_hashes={p.name:sha(p) for p in HERE.glob('*.py')})
    write(output/'report.json',summary)
    lines=['# B 与新风险方案短程检查','','## 本轮做了什么','',
        '冻结 Unicorn 1500轮实验中验证选出的1050轮最佳权重。在6个新开发交通种子上采集完整3600秒；用整种子留一的固定岭探针检验信息增量。随后在其中4个种子的12处状态，对5个候选相位各作6次120秒冻结续行分支（含60秒统计）。没有PPO更新，没有训练新的风险策略。',
        '', 'CPU单线程、不使用GPU、不操作其他进程；复用冻结源文件与权重，未修改正式项目。CPU策略随机流属于新诊断协议，不是原GPU最终评测复现。',
        '', '## B：有信息，拥堵时的有效放行仍弱','',
        '| 预测范围 | 原观测+完整GRU 到达MAE | 加B 到达MAE | 降幅 | 原观测+完整GRU 放行MAE | 加B 放行MAE | 降幅 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for p in b['probes']:
        a=p['pooled_metrics']['raw_gru'];z=p['pooled_metrics']['raw_gru_b'];g=p['pooled_relative_gains']['raw_gru_b_vs_raw_gru']
        lines.append(f"| {p['horizon_seconds']}秒 | {a['arrival_50m']['mae']:.4f} | {z['arrival_50m']['mae']:.4f} | {g['arrival_50m']['mae']:.2%} | {a['realized_discharge']['mae']:.4f} | {z['realized_discharge']['mae']:.4f} | {g['realized_discharge']['mae']:.2%} |")
    lines += ['', '单位为每节点决策、所选相位唯一来车车道内的车辆数。到达定义为首次进入末50米，实际放行定义为驶离进口道路。15秒两目标、30秒两目标在六个留出种子上均改善；不能把12000个相关节点样本当成12000个独立实验。',
        '', '15秒拥堵组的到达/放行误差仅下降8.73%/1.76%，30秒为8.46%/6.63%。补充当前下游接收特征后，15秒放行MAE由1.3344降到1.2838，仍是预测证据。原观测/GRU可能以非线性方式保存更多信息，本轮只比较固定线性探针。',
        '', '固定自由流传播在拥堵入边组的MAE约40–49秒，42%–50%的匹配误差超过15秒；畅通组MAE约3–4秒。原全路段自由流与末50米事件有几何偏移，不能把修正事件位置等同于解决排队延迟。慢车辆删失、少量teleport-ending及秒级离散限制详见B报告。',
        '', '**判断：不能因之前B策略平均ATT没有改善，就认定历史信息无用；也不宜原样加长B训练。** 更值得验证的是：可靠到达估计结合当前排队、候选相位有效绿灯、下游未来排空和竞争方向需求，能否改善拥堵时的有效放行判断。必须限制边界等待与完成量损失；不能用静态占有率长时间禁止上游放行。',
        '', '## 风险方案1：联合候选相位的尾部成本信用','',
        '统一旧策略混合分布阈值、非均匀权重、尾部分位边界质量、风险惩罚方向和信用中心化的数学检查通过。SUMO分支只改第一个焦点路口动作，之后由冻结Unicorn续行；同一重复保持策略随机流和初始SUMO状态/RNG一致。动作分歧后不保证每辆车逐项消耗相同随机数。',
        '', '| 窗口 | 分支基线平均成本 | 训练重复选相后留出平均成本 | 相对减少 | 改善/持平/变差状态 | 所有候选风险分数并列 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['horizon']}秒 | {r['baseline_mean']:.2f} | {r['selected_mean']:.2f} | {r['relative_reduction']:.4%} | {r['improved']}/{r['equal']}/{r['degraded']} | {r['all_candidates_tied']}/12 |")
    lines += ['', '成本单位为含入网等待的全网未完成需求车辆·秒。选相只用前三次重复，后三次只评估；这是有仿真标签的样本拆分排序诊断，既不是学成的Critic，也不是新策略完整3600秒ATT。风险分数并列时当前诊断取最小相位编号，不能解释成真实混合GAE+风险惩罚策略会同样切相。',
        '', '**未出现稳定短程收益。** 20%尾部配合三次留出重复，经验尾部值实际等于三次中的最大值，不能作可靠CVaR估计。120秒有7/12处全部候选的训练风险分数并列；仅凭更多策略噪声重复，不能补足独立交通尾部场景。',
        '', '12处重复fork与父进程连续续行的动作、逐秒需求账和末态车辆hash全部一致；对应4个种子的父轨迹还与B采集完全相同。没有使用有缺陷的SUMO XML恢复。',
        '', '**下一步：暂不据此开300/1500轮风险训练。** 如果保留此方向，应先让联合动作成本预测在独立交通种子上校准并识别相位差异；风险分数相同或证据不足时保留原策略的均值收益驱动。不能把纯尾部argmin的任意并列处理当成改进机制。全局成本覆盖边界等待，但单路口一个动作对全网完成量的贡献会延迟，需检查信用时域和信噪比。',
        '', '## 风险方案2：累计风险状态与整轨迹效用','',
        f"冻结阈值的枚举两步MDP检查通过：增广状态效用优势梯度与完整轨迹目标直接求导的最大差为{math['r2']['gradient_error']:.3g}；直接用条件CVaR-Q替换则不一致。过去累计成本不同，会改变同一物理状态下的动作偏好。", 
        '', '**这只验证公式，未验证交通收益。** 目前没有训练该方案的全程成本分布Critic或Actor，不能用短窗分支证明整轨迹风险优化有效。真实实现要保留累计已付成本、剩余时域及终端效用；效用递推不能照搬原折扣。若Actor读取全局累计成本，还需明确广播信息与去中心化执行边界。',
        '', '本轮不支持立即投入它的长程训练；其目标和实现改动比方案1更大，优先级低于已有明确信息增量的B重构。',
        '', '## 建议顺序','',
        '1. 优先重构B的“可靠到达→有效放行”机制，先固定到达/放行目标和信息使用方式，再开展一轮明确对照的训练；避免继续叠加历史维度。',
        '2. 两个新风险方案保留为候选；方案1先过独立场景的成本校准与相位排序门槛，方案2暂缓。不要把数学检查通过或分支潜力当成超过Unicorn的证据。',
        '3. 本轮没有新策略ATT、AWT、AQL的最终评测结论，也没有启动长程训练。',
        '', '## 证据文件','', '../b_analysis_v1/report.md、../b_analysis_v1/report.json、../risk_v1/results.json、../math.json；可用README中的命令复现。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(output/'report.md')
if __name__=='__main__':summarize()
