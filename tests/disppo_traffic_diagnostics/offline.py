"""Grouped, no-simulation comparison of mean, single-quantile and distribution costs."""
import argparse
import fcntl
from pathlib import Path
import time

from common import HERE, RISK, VERSION, code_hashes, cpu_environment, digest, low_priority, output_path, read, sha, verified_risk_records, write


def load_records(reference, collected=False):
    import numpy as np
    from prediction import features, targets
    if not collected:
        rows,manifest=verified_risk_records(reference)
    else:
        protocol=read(reference/'protocol.json')
        if protocol['version']!=VERSION or protocol['options']['smoke']:
            raise ValueError('Need completed full-size new collection, not correctness smoke data')
        rows=[];manifest={'protocol.json':sha(reference/'protocol.json')}
        for method in protocol['options']['methods']:
            for seed in protocol['options']['seeds']:
                p=reference/'trials'/f'{method}_{seed}.json';d=read(p)
                if d['identity']!=digest(protocol) or sha(p.with_suffix('.npz'))!=d['arrays_sha256']:
                    raise ValueError('Collected trajectory identity mismatch')
                rows.append((p,d));manifest[str(p)]=sha(p);manifest[str(p.with_suffix('.npz'))]=d['arrays_sha256']
    result=[]
    for p,d in rows:
        with np.load(p.with_suffix('.npz'))as z:a={k:z[k]for k in z.files}
        n=min(240,len(a['quantiles']))
        fs,persist=features(a,n)
        result.append(dict(method=d['method'],traffic_seed=d['case']['traffic_seed'],
            features=fs,persistence=persist,targets={h:targets(a,n,h)for h in (4,8)},path=str(p)))
    return result,manifest


def evaluate(records,steps,stride):
    import numpy as np
    from prediction import LEVELS, TARGETS, fit_heads, metrics
    result={}
    for method in sorted({r['method']for r in records}):
        group=[r for r in records if r['method']==method]
        traffic=sorted({r['traffic_seed']for r in group})
        if len(traffic)<3:raise ValueError('At least three whole traffic seeds needed for grouped folds')
        result[method]={}
        for h in (4,8):
            target_names=list(TARGETS)
            if all('blocked_green_proxy' in r['targets'][h]for r in group):target_names.append('blocked_green_proxy')
            for target in target_names:
                folds=[]
                for held in traffic:
                    tr=[r for r in group if r['traffic_seed']!=held];te=[r for r in group if r['traffic_seed']==held]
                    y=np.concatenate([r['targets'][h][target][::stride]for r in tr])
                    yt=np.concatenate([r['targets'][h][target][::stride]for r in te])
                    threshold=float(np.quantile(y,.9))
                    methods={}
                    constants=np.broadcast_to(np.quantile(y,LEVELS),(len(yt),17))
                    methods['historical_distribution']=metrics(constants,yt,threshold,'distribution')
                    persistence=np.concatenate([r['persistence'][target][::stride]for r in te])[:,None]
                    methods['persistence']=metrics(persistence,yt,threshold,'mean')
                    for family in ('current','history'):
                        x=np.concatenate([r['features'][family][::stride]for r in tr])
                        xt=np.concatenate([r['features'][family][::stride]for r in te])
                        for name,q in fit_heads(x,y,xt,steps=steps).items():
                            methods[family+'_'+name]=metrics(q,yt,threshold,name)
                    folds.append(dict(heldout_traffic_seed=held,training_seeds=[s for s in traffic if s!=held],
                                      train_samples=len(y),test_samples=len(yt),models=methods))
                macro={}
                for name in folds[0]['models']:
                    macro[name]={}
                    for metric in ('mean_rmse','mean_mae','q80_pinball','q80_coverage','q80_strict_coverage','q80_calibration_violation','crps','pr_auc_ap'):
                        vals=[f['models'][name][metric]for f in folds]
                        macro[name][metric]=float(np.mean(vals))if all(v is not None for v in vals)else None
                key=f'{target}_H{h}'
                result[method][key]=dict(folds=folds,macro=macro)
                print(f'[Offline] {method} {key}: mean/current={macro["current_mean"]["mean_rmse"]:.3f}, '
                      f'mean/history={macro["history_mean"]["mean_rmse"]:.3f}, '
                      f'q80 pinball single/full={macro["history_single_q80"]["q80_pinball"]:.3f}/'
                      f'{macro["history_distribution"]["q80_pinball"]:.3f}',flush=True)
    return result


def execute(reference,output,steps=200,stride=4,collected=False):
    cpu_environment();low_priority()
    output=output_path(output);reference=Path(reference).resolve()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'operation.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        records,manifest=load_records(reference,collected)
        protocol=dict(version=VERSION,reference=str(reference),inputs=manifest,scripts=code_hashes(),
            steps=steps,stride=stride,collected=collected,
            targets='H=4/8: mean future outstanding demand, pending demand, decision-boundary full-queue proxy.',
            split='Leave one ENTIRE traffic seed out, including all its policy repetitions; train-only scaling and q90 event threshold.',
            head='Identical standardized linear features. Ridge mean, mean+empirical residual distribution, '
                 'q80 pinball, 17 ordered conditional quantiles. Quantile heads warm-start from TRAINING ridge/residual quantiles.',
            primary='disppo/all_unfinished_H8; current vs history and history single-q80 vs full distribution',
            optimizer_updates_to_Unicorn=0)
        if (output/'protocol.json').exists()and read(output/'protocol.json')!=protocol:
            raise ValueError('Different frozen inputs/code/options; choose a new --output')
        write(output/'protocol.json',protocol)
        if (output/'report.json').exists():
            cached=read(output/'report.json')
            if cached['identity']!=digest(protocol):raise ValueError('Cached report identity mismatch')
            print('[Cached]',output/'report.md',flush=True);return cached
        began=time.monotonic();results=evaluate(records,steps,stride)
        result=dict(status='exploratory_prediction_only_no_policy_candidate_selected',identity=digest(protocol),
            methods=results,record_count=len(records),wall_seconds=time.monotonic()-began,
            optimizer_updates_to_Unicorn=0,
            limits=['Three archived traffic seeds only; descriptive grouped folds, not sufficient independent generalization evidence.',
                'Policy repeats, adjacent states and overlapping windows are correlated; no iid confidence intervals.',
                'Only finite H4/H8 cost windows are predicted. Return Critic quantiles are not cost quantiles.',
                'Physical/global inputs are centralized diagnostics, not certified existing Actor observations.',
                'Queue snapshot targets are proxies; no confirmed physical spillback label is available in old arrays.',
                'Pending/blocked costs have point masses: valid quantiles satisfy P(Y<q)<=tau<=P(Y<=q), not necessarily coverage==tau.',
                'No risk Actor or PPO training follows automatically, regardless of probe scores.'])
        write(output/'report.json',result)
        lines=['# 交通成本预测：期望值、单分位数与完整分布', '',
            f'复用 {len(records)} 条冻结轨迹；Unicorn 更新数为0。整交通种子留出，H4=60秒、H8=120秒。',
            '同一输入族内使用相同标准化线性特征；history只增加过去15/30/60/120秒的变化。', '',
            '|模型|目标/视野|当前均值RMSE|历史均值RMSE|历史单q80 Pinball|历史分布q80 Pinball|分布q80覆盖率|分布AP|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for method,items in results.items():
            for key,value in items.items():
                m=value['macro'];d=m['history_distribution'];ap='null'if d['pr_auc_ap']is None else f'{d["pr_auc_ap"]:.3f}'
                lines.append(f'|{method}|{key}|{m["current_mean"]["mean_rmse"]:.3f}|{m["history_mean"]["mean_rmse"]:.3f}|{m["history_single_q80"]["q80_pinball"]:.3f}|{d["q80_pinball"]:.3f}|{d["q80_coverage"]:.3f}|{ap}|')
        lines+=['','完整逐折、MAE、CRPS近似、17点覆盖率、事件正负例数见 report.json。',
                'JSON另含“均值+训练折经验残差分布”对照。单q80/完整分布均从训练折均值和残差分位数初始化，避免冷启动拟合差异。',
                '单分位数没有完整CDF，CRPS为null；均值预测作为点质量分布，其CRPS等于MAE。',
                'AP按未来成本超过训练折q90定义；它不是“真实回溢识别率”。缺任一类别时为null。',
                'pending等目标有零点质量；同时报告严格/非严格覆盖率，按覆盖区间检查分位数，不能要求单一覆盖率恰好80%。',
                '不根据本报告自动选风险权重或启动Actor训练；完整分布若不优于单q80，应优先保留简单方案。']
        (output/'report.md').write_text('\n'.join(lines)+'\n')
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=RISK)
    p.add_argument('--output',type=Path,default=HERE/'results/offline_cached')
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--collected',action='store_true')
    args=p.parse_args()
    if args.steps<1 or args.stride<1:p.error('steps and stride must be positive')
    execute(args.reference,args.output,args.steps,args.stride,args.collected)
