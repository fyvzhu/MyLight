"""Read-only B information/lag diagnostics; no traffic or policy training.

Events row s describes (s,s+1]. A decision at integer t uses rows [t:t+h].
Only the actually chosen phase's UNIQUE incoming lanes define the targets.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
FAMILIES = ('raw','raw_gru','raw_gru_b','raw_gru_b_physical')
TARGETS = ('arrival_50m','realized_discharge')
ALPHA = 1.0
# Predeclared, never selected using prediction errors or held-out seed statistics.
LATE_SECOND = 2700
QUEUE_THRESHOLD = 0.1
ENTRY_QUEUE_THRESHOLD = 1.0
OCCUPANCY_THRESHOLD = 0.7


def checked_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(RESULTS.resolve()) or path == RESULTS.resolve():
        raise ValueError('output must be inside this experiment results tree')
    return path


def _finite(name, values):
    try:
        finite=np.isfinite(values).all()
    except TypeError as exc:
        raise ValueError(name + ' must contain numeric data') from exc
    if not finite:
        raise ValueError(name + ' contains nonfinite data')


def build_samples(data, horizon, stride=1):
    """Construct decision/node rows without reading any future feature values."""
    if not isinstance(horizon, (int,np.integer)) or horizon <= 0:
        raise ValueError('horizon must be a positive integer')
    if stride not in (1,2,3):
        raise ValueError('decision stride must be 1, 2, or 3')
    required=('obs','actions','phase','attributes','valid','b_context','physical','gru','seconds',
              'arrival_seconds','discharge_seconds','service','incoming_lane_ids','global_cost_seconds','seed')
    missing=[key for key in required if key not in data]
    if missing:raise ValueError('missing data fields: '+', '.join(missing))
    obs=np.asarray(data['obs']); actions=np.asarray(data['actions'])
    if obs.ndim!=4 or obs.shape[-1]!=8 or any(dim==0 for dim in obs.shape):
        raise ValueError('obs must have shape [T,N,M,8]')
    t,n,m,_=obs.shape; phase=np.asarray(data['phase'])
    if phase.ndim!=3 or phase.shape[0]!=n or phase.shape[2]!=m or phase.shape[1]==0:
        raise ValueError('phase must have shape [N,P,M]')
    p=phase.shape[1]
    expected={'phase':(n,p,m),'attributes':(n,p,55),'valid':(n,p),
              'actions':(t,n),'b_context':(t,n,p,6),'physical':(t,n,p,8)}
    for key,shape in expected.items():
        if np.asarray(data[key]).shape!=shape: raise ValueError(key+' has wrong shape')
        _finite(key,np.asarray(data[key]))
    _finite('obs',obs)
    if np.any(phase<0):raise ValueError('phase weights must be nonnegative')
    if not np.isin(data['valid'],[0,1]).all():raise ValueError('valid mask must be binary')
    gru=np.asarray(data['gru'])
    if gru.ndim!=3 or gru.shape[:2]!=(t,n) or gru.shape[-1]==0: raise ValueError('gru must have shape [T,N,H]')
    _finite('gru',gru)
    seconds=np.asarray(data['seconds'])
    if seconds.shape!=(t,) or not np.isfinite(seconds).all() or not np.equal(seconds,np.floor(seconds)).all() or np.any(seconds<0) or np.any(np.diff(seconds)<=0):
        raise ValueError('seconds must be strictly increasing nonnegative integers')
    if not np.equal(actions,np.floor(actions)).all() or np.any(actions<0) or np.any(actions>=p):
        raise ValueError('action is outside the phase range')
    actions=actions.astype(int)
    valid=np.asarray(data['valid'],bool)
    if not valid[np.arange(n)[None,:],actions].all(): raise ValueError('action selects an invalid phase')
    arrivals=np.asarray(data['arrival_seconds']);discharge=np.asarray(data['discharge_seconds'])
    if arrivals.ndim!=2 or arrivals.shape!=discharge.shape: raise ValueError('event arrays must align [S,L]')
    for key,array in [('arrival_seconds',arrivals),('discharge_seconds',discharge)]:
        _finite(key,array)
        if np.any(array<0) or not np.equal(array,np.floor(array)).all():
            raise ValueError('event counts must be nonnegative integers')
    cost=np.asarray(data['global_cost_seconds'])
    if cost.shape!=(len(arrivals),):raise ValueError('global_cost_seconds must have shape [S]')
    _finite('global_cost_seconds',cost)
    if np.any(cost<0):raise ValueError('global_cost_seconds must be nonnegative')
    service=np.asarray(data['service'])
    if service.shape!=(n,p,arrivals.shape[1]) or not np.isin(service,[0,1]).all():
        raise ValueError('service must be binary [N,P,L] for unique incoming lanes')
    lanes=np.asarray(data['incoming_lane_ids'])
    if lanes.shape!=(arrivals.shape[1],) or len(set(lanes.tolist()))!=len(lanes):
        raise ValueError('incoming_lane_ids must be unique and event-aligned')
    indices=np.arange(0,t,stride)
    indices=indices[seconds[indices]+horizon<=len(arrivals)]
    if not len(indices): raise ValueError('no complete future windows')
    secs=seconds[indices].astype(int);a=actions[indices]; nodes=np.arange(n)[None,:]
    weights=phase[nodes,a]
    denom=weights.sum(-1,keepdims=True)
    if np.any(denom<=0): raise ValueError('chosen phase has no served movements')
    # Preserve every movement, including movements unserved by the chosen phase.
    # Averaging only served movements would weaken the baseline and inflate B gain.
    raw_obs=obs[indices].reshape(len(indices),n,m*8)
    attrs=np.asarray(data['attributes'])[nodes,a]
    # Keep phase identity and absolute clock; neither contains a future value.
    identity=np.eye(p)[a]
    clock=np.stack([secs/3600.,np.sin(2*np.pi*secs/3600.),np.cos(2*np.pi*secs/3600.)],-1)
    clock=np.broadcast_to(clock[:,None,:],(len(indices),n,3))
    raw=np.concatenate([raw_obs,attrs,identity,clock],-1).reshape(len(indices)*n,-1)
    full_gru=gru[indices].reshape(len(indices)*n,-1)
    b=np.asarray(data['b_context'])[indices[:,None],nodes,a].reshape(len(indices)*n,6)
    physical=np.asarray(data['physical'])[indices[:,None],nodes,a].reshape(len(indices)*n,8)
    features={'raw':raw,'raw_gru':np.concatenate([raw,full_gru],1)}
    features['raw_gru_b']=np.concatenate([features['raw_gru'],b],1)
    # Channel 4/5 are true movement-weighted q*free and q*tail, not product of means.
    features['raw_gru_b_physical']=np.concatenate([features['raw_gru_b'],physical],1)
    targets=[]
    selected=service[nodes,a]
    for events in (arrivals,discharge):
        prefix=np.concatenate([np.zeros((1,events.shape[1])),np.cumsum(events,axis=0)],0)
        future=prefix[secs+horizon]-prefix[secs]
        targets.append((future[:,None,:]*selected).sum(-1).reshape(-1))
    return {'features':features,'y':np.stack(targets,-1),'seconds':np.repeat(secs,n),
            'congested':(physical[:,0]>=QUEUE_THRESHOLD)|(physical[:,2]>=.5),
            'linked_fraction':b[:,5],
            'seed':int(data['seed']),'dropped_incomplete_decisions':int(np.sum(seconds[np.arange(0,t,stride)]+horizon>len(arrivals)))}


def fit_ridge(x,y):
    """Fixed alpha=1, TRAIN-only population scaling and unpenalized intercept."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x): raise ValueError('invalid ridge training rows')
    _finite('train x',x);_finite('train y',y)
    mean=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-12,scale,1.)
    z=(x-mean)/scale;intercept=y.mean(0)
    coef=np.linalg.solve(z.T@z+ALPHA*np.eye(x.shape[1]),z.T@(y-intercept))
    return {'mean':mean,'scale':scale,'coef':coef,'intercept':intercept}


def predict_ridge(model,x):
    return (np.asarray(x)-model['mean'])/model['scale']@model['coef']+model['intercept']


def _metrics(y,pred):
    if not len(y): return None
    error=pred-y
    return {name:{'mae':float(np.abs(error[:,i]).mean()),'rmse':float(np.sqrt(np.square(error[:,i]).mean())),
                  'bias':float(error[:,i].mean()),'target_mean':float(y[:,i].mean())}
            for i,name in enumerate(TARGETS)}


def _gain(baseline,augmented):
    if baseline is None or augmented is None:return None
    return {name:{metric:float((baseline[name][metric]-augmented[name][metric])/baseline[name][metric])
                  if baseline[name][metric]>1e-12 else None for metric in ('mae','rmse')} for name in TARGETS}


COMPARISONS = (('raw','raw_gru'),('raw_gru','raw_gru_b'),('raw_gru_b','raw_gru_b_physical'))


def _group_masks(rows):
    fraction=rows['linked_fraction']
    return {'late':rows['seconds']>=LATE_SECOND,'congested':rows['congested'],'free':~rows['congested'],
            'fully_linked':fraction>=1-1e-6,'mixed':(fraction>1e-6)&(fraction<1-1e-6),
            'external_only':fraction<=1e-6}


def evaluate_horizon(datasets,horizon,stride=3):
    rows=[build_samples(d,horizon,stride) for d in datasets]
    if len(rows)<2 or len({r['seed'] for r in rows})!=len(rows): raise ValueError('need at least two distinct whole seeds')
    folds=[];pooled={name:[] for name in FAMILIES};truth=[]
    for held,test in enumerate(rows):
        train=[r for j,r in enumerate(rows) if j!=held]
        y=np.concatenate([r['y'] for r in train]);fold={'test_seed':test['seed'],'train_seeds':[r['seed'] for r in train],
            'train_rows':len(y),'test_rows':len(test['y']),'families':{},'relative_gains':{},
            'dropped_incomplete_decisions':test['dropped_incomplete_decisions']}
        masks=_group_masks(test)
        for family in FAMILIES:
            x=np.concatenate([r['features'][family] for r in train]);model=fit_ridge(x,y)
            pred=predict_ridge(model,test['features'][family]);pooled[family].append(pred)
            fold['families'][family]={'feature_count':x.shape[1],'metrics':_metrics(test['y'],pred),
                'groups':{key:{'count':int(mask.sum()),'metrics':_metrics(test['y'][mask],pred[mask])} for key,mask in masks.items()}}
        for base,aug in COMPARISONS:
            fold['relative_gains'][aug+'_vs_'+base]=_gain(fold['families'][base]['metrics'],fold['families'][aug]['metrics'])
        fold['group_relative_gains']={group:{aug+'_vs_'+base:_gain(fold['families'][base]['groups'][group]['metrics'],
            fold['families'][aug]['groups'][group]['metrics']) for base,aug in COMPARISONS} for group in masks}
        folds.append(fold);truth.append(test['y'])
    all_y=np.concatenate(truth);all_pred={family:np.concatenate(pred) for family,pred in pooled.items()}
    overall={family:_metrics(all_y,pred) for family,pred in all_pred.items()}
    pooled_groups={}
    for group in _group_masks(rows[0]):
        mask=np.concatenate([_group_masks(row)[group] for row in rows])
        metrics={family:_metrics(all_y[mask],pred[mask]) for family,pred in all_pred.items()}
        pooled_groups[group]={'count':int(mask.sum()),'families':metrics,
            'relative_gains':{aug+'_vs_'+base:_gain(metrics[base],metrics[aug]) for base,aug in COMPARISONS}}
    return {'horizon_seconds':horizon,'folds':folds,'pooled_metrics':overall,'pooled_groups':pooled_groups,
            'pooled_relative_gains':{aug+'_vs_'+base:_gain(overall[base],overall[aug]) for base,aug in COMPARISONS}}


def _quantiles(x):
    if not len(x):return None
    return {name:float(value) for name,value in zip(('q05','q25','q50','q75','q95'),np.quantile(x,[.05,.25,.5,.75,.95]))}


def _fixed_lag_errors(error):
    if not len(error):return None
    return {'mae':float(np.abs(error).mean()),'bias':float(error.mean()),
            'rmse':float(np.sqrt(np.square(error).mean())),
            'fraction_absolute_error_gt15':float((np.abs(error)>15.).mean())}


def lag_summary(data):
    pairs=np.asarray(data['lag_pairs'],dtype=float)
    if pairs.ndim!=2 or pairs.shape[1]!=6: raise ValueError('lag_pairs must be [K,6]')
    _finite('lag_pairs',pairs)
    observed=pairs[:,1]-pairs[:,0]
    if np.any(observed<0) or np.any(pairs[:,2:4]<0):raise ValueError('negative matched travel/freeflow time')
    if np.any(pairs[:,3]>pairs[:,2]+1e-6):raise ValueError('entry-to-50m freeflow exceeds full edge freeflow')
    def summarize(mask):
        x=pairs[mask];lag=observed[mask]
        # Collector column 3 is (length-50)/speed, already ENTRY -> last-50m.
        full_error=lag-x[:,2];to_50m_error=lag-x[:,3]
        return {'count':int(mask.sum()),'observed_seconds':_quantiles(lag),
                'freeflow_full_seconds':_quantiles(x[:,2]),'freeflow_to_50m_seconds':_quantiles(x[:,3]),
                'residual_full_edge_seconds':_quantiles(full_error),
                'residual_to_50m_seconds':_quantiles(to_50m_error),
                'full_edge_geometric_offset_seconds':_quantiles(x[:,2]-x[:,3]),
                'fixed_lag_errors':{'full_edge':_fixed_lag_errors(full_error),'to_50m':_fixed_lag_errors(to_50m_error)}}
    congested=(pairs[:,4]>=ENTRY_QUEUE_THRESHOLD)|(pairs[:,5]>=OCCUPANCY_THRESHOLD)
    short=observed<.5*pairs[:,3];keep=~short
    return {'seed':int(data['seed']),'matched_count':len(pairs),'all':summarize(np.ones(len(pairs),bool)),
            'groups':{'congested':summarize(congested),'free':summarize(~congested)},
            'short_match_sensitivity':{'rule':'observed < 0.5 * entry_to_50m_freeflow',
                'flagged_count':int(short.sum()),'retained_count':int(keep.sum()),'all':summarize(keep),
                'groups':{'congested':summarize(keep&congested),'free':summarize(keep&~congested)},
                '解释':'预声明异常匹配敏感性分析，不证明异常原因，且不改变任何监督探针样本或标签。'},
            'matching_censor_metadata':data.get('metadata',{}),
            '解释':'仅connected边匹配车辆的条件分布；删失、初次观测和teleport结束重现可能造成选择偏差，不能视为全体无偏时延。'}


def analyze(datasets,horizons=(15,30),stride=3):
    try:
        from threadpoolctl import threadpool_limits
        context=threadpool_limits(limits=1)
    except ImportError:
        context=nullcontext()
    lags=[lag_summary(d) for d in datasets]
    with context:
        probes=[evaluate_horizon(datasets,h,stride) for h in horizons]
    return {'标题':'B 信息与传播时延诊断','protocol':{'split':'whole-traffic-seed leave-one-out',
        'ridge_alpha':ALPHA,'scaling':'TRAIN-only population mean/std; intercept unpenalized','decision_stride':stride,
        'targets':list(TARGETS),'event_alignment':'row s=(s,s+1]; future rows [t:t+h]',
        'feature_scope':'all original movement observations flattened (M*8), chosen 55 attributes, chosen identity, clock; complete original GRU; chosen B6; optional physical8',
        'late_second':LATE_SECOND,'queue_density_threshold':QUEUE_THRESHOLD,'entry_tail_threshold':.5,
        'lag_entry_queue_threshold':ENTRY_QUEUE_THRESHOLD,'lag_edge_occupancy_threshold':OCCUPANCY_THRESHOLD,
        'coverage_groups':'chosen B context column 5: fully_linked >=1-1e-6, external_only <=1e-6, otherwise mixed',
        'lag_columns':['entry_time','arrival_time','full_edge_freeflow','entry_to_50m_freeflow','entry_queue','edge_occupancy'],
        'short_match_rule':'observed <0.5*entry_to_50m_freeflow; lag sensitivity only',
        'seed_source':'outer seed / NPZ filename; nested summary.traffic_seed may be stale default 1'},
        'seeds':[int(d['seed']) for d in datasets],'probes':probes,'lags':lags,
        '结论边界':['仅冻结基线策略轨迹上的监督诊断，未训练新的交通策略。',
        '留一整种子避免相邻节点/时间随机切分泄漏；预处理仅拟合训练种子。',
        '目标是实际所选相位车道的未来到达与实际放行，不是反事实相位服务能力。',
        'B 增益不等于策略改善或受控预测因果证据；岭探针线性能力不足也不能证明信息不存在。',
        '30秒实际放行受到后续原策略动作影响；特征仅包含决策时已知量。',
        'B仅覆盖connected上游边；fully_linked分组可检验有覆盖的目标，mixed不等于linked-only车道标签。',
        '迟到达与删失车辆可能选择性缺失；全路段自由流时延与50米到达事件存在几何偏移。',
        'teleport-start已排除，但teleport-ending重现未单独标记，可能造成伪短时延；异常匹配剔除仅作时延敏感性分析。',
        '时延基于每秒首次观测，具有约1秒离散误差；边界random_free插入不属于完整入边传播，lag_pairs已限connected边。',
        '外层seed和NPZ文件名为实际交通种子；嵌套summary.traffic_seed可能保留默认1，不作为种子依据。']}


def render_markdown(report):
    lines=['# B 信息与传播时延诊断','','整交通种子留一验证；训练种子内标准化，固定岭正则 1。',
           '', '未训练新的交通策略。预测增益仅描述观测信息，不构成因果证据。','',
           '原始特征保留全部 movement 观测，并含所选相位属性与标识；原始 GRU 全维保留。未来目标只统计所选相位的唯一来车车道。','']
    for probe in report['probes']:
        lines += [f"## 未来 {probe['horizon_seconds']} 秒",'', '| 特征族 | 到达 MAE | 实际放行 MAE |','|---|---:|---:|']
        for family,metrics in probe['pooled_metrics'].items():
            lines.append(f"| {family} | {metrics['arrival_50m']['mae']:.6g} | {metrics['realized_discharge']['mae']:.6g} |")
        lines += ['','B 相对完整GRU基线的 MAE 降幅；正值为误差减少，负值为误差增加。',
                  '', '| 分组 | 节点决策样本数 | 到达增益 | 实际放行增益 |','|---|---:|---:|---:|']
        for group,values in probe['pooled_groups'].items():
            gain=values['relative_gains']['raw_gru_b_vs_raw_gru']
            arrival='—' if gain is None or gain['arrival_50m']['mae'] is None else f"{gain['arrival_50m']['mae']:.2%}"
            discharge='—' if gain is None or gain['realized_discharge']['mae'] is None else f"{gain['realized_discharge']['mae']:.2%}"
            lines.append(f"| {group} | {values['count']} | {arrival} | {discharge} |")
        lines += ['','fully_linked 表示所选相位的全部服务车道均有B覆盖；mixed目标仍包含外边界车道。late为2700秒后，拥堵定义见JSON。',
                  '每折误差、相对增益、分组原始误差和完整RMSE见 report.json。','']
    lines += ['## 固定传播时延误差','',
              'col3已是入边到末50米的自由流时延；几何偏移=全边自由流−col3。异常短匹配判据为观测时延<0.5×col3，仅用于稳健性分析。','',
              '| 实际种子 | 匹配数 | 全边MAE秒 | 到50米MAE秒 | 到50米误差>15秒占比 | 异常短匹配数 | 剔除后MAE秒 | 剔除后>15秒占比 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for lag in report['lags']:
        error=lag['all']['fixed_lag_errors'];robust=lag['short_match_sensitivity'];kept=robust['all']['fixed_lag_errors']['to_50m']
        if error['to_50m'] is None:
            lines.append(f"| {lag['seed']} | 0 | — | — | — | 0 | — | — |")
            continue
        kept_mae='—' if kept is None else f"{kept['mae']:.3f}"
        kept_tail='—' if kept is None else f"{kept['fraction_absolute_error_gt15']:.2%}"
        lines.append(f"| {lag['seed']} | {lag['matched_count']} | {error['full_edge']['mae']:.3f} | {error['to_50m']['mae']:.3f} | {error['to_50m']['fraction_absolute_error_gt15']:.2%} | {robust['flagged_count']} | {kept_mae} | {kept_tail} |")
    lines += ['','## 解释限制','','完整逐种子时延分位数、拥堵/畅通分组、原始删失元数据见 report.json。','']
    lines.extend('- '+item for item in report['结论边界'])
    return '\n'.join(lines)+'\n'


def load_datasets(path):
    path=Path(path).resolve()
    if not path.is_relative_to(RESULTS.resolve()): raise ValueError('input must be inside owned results tree')
    folder=path/'b' if (path/'b').is_dir() else path
    files=sorted(folder.glob('seed_*.npz'))
    if len(files)<2:raise ValueError('at least two complete seed NPZ files required')
    result=[]
    for file in files:
        with np.load(file,allow_pickle=False) as archive:data={k:archive[k] for k in archive.files}
        data['seed']=int(file.stem.removeprefix('seed_'))
        metadata=file.with_suffix('.json')
        if not metadata.exists():raise ValueError('missing matching/censor metadata: '+str(metadata))
        data['metadata']=json.loads(metadata.read_text())
        result.append(data)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stride',type=int,choices=(1,2,3),default=3)
    args=parser.parse_args(argv);out=checked_output(args.output)
    if (out/'report.json').exists() or (out/'report.md').exists():raise ValueError('refusing to overwrite existing reports')
    datasets=load_datasets(args.input);report=analyze(datasets,stride=args.stride)
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive creation keeps existing evidence immutable even on a racing invocation.
    with (out/'report.json').open('x') as handle:json.dump(report,handle,ensure_ascii=False,indent=2,allow_nan=False)
    with (out/'report.md').open('x') as handle:handle.write(render_markdown(report))
    print(json.dumps({'报告目录':str(out),'种子数':len(datasets)},ensure_ascii=False))


if __name__=='__main__':main()
