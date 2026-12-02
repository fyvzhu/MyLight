"""Separate boundary backlog, physical exposure proxies and finite-return value bias."""
from pathlib import Path

from common import digest, read, sha, write


def execute(study):
    import numpy as np
    study=Path(study);p=read(study/'protocol.json');opt=p['options'];rows=[]
    cut=opt['seconds'];n=cut//15
    for method in opt['methods']:
        for seed in opt['seeds']:
            f=study/'trials'/f'{method}_{seed}.json';d=read(f)
            if d['identity']!=digest(p)or sha(f.with_suffix('.npz'))!=d['arrays_sha256']:
                raise ValueError('Report input integrity failure')
            with np.load(f.with_suffix('.npz'))as a:
                q=a['quantiles'].mean(-1);rewards=a['rewards'];blocked=a['blocked_green_proxy'][:cut]
                periods=[]
                for start,stop in ((0,min(1200,cut)),(1200,min(2400,cut)),(2400,cut)):
                    if start>=stop:continue
                    r=dict(start=start,stop=stop,pending_vehicle_seconds=int(a['second_counters'][start:stop,3].sum()),
                        blocked_green_junction_seconds=float(blocked[start:stop].sum()),value_probes={})
                    for h in ([2,4]if opt['smoke']else[40,80]):
                        if len(rewards)<n+h:raise ValueError('Missing finite-return continuation')
                        truth=np.array([(rewards[i:i+h]*(.95**np.arange(h))[:,None]).sum(0)for i in range(n)])
                        err=q[start//15:stop//15]-truth[start//15:stop//15]
                        r['value_probes'][str(h)]=dict(bias=float(err.mean()),rmse=float(np.sqrt((err**2).mean())),
                            omitted_discount_tail_mass=float(.95**h))
                    periods.append(r)
                row=dict(method=method,seed=seed,original_metrics_match=d['original_metrics_match'],
                    ATT=d['metrics']['ATT'],completed=d['metrics']['completed_vehicles'],
                    all_unfinished_vehicle_seconds=d['all_unfinished_vehicle_seconds'],
                    pending_vehicle_seconds=d['pending_vehicle_seconds'],
                    terminal=d['counters_at_cut'],periods=periods,
                    blocked_green_junction_seconds=float(blocked.sum()),
                    any_exit_entry_queue_fraction=float(a['junction_physical'][:n,:,3].mean()))
                rows.append(row)
    result=dict(status='correctness_smoke_only'if opt['smoke']else'physical_proxy_diagnosis_complete',
        identity=digest(p),rows=rows,optimizer_updates=0,
        limits=['Green+incoming queue+stopped downstream tail near lane entry is an exposure proxy, not proven causal spillback.',
            'Footprint storage is coarse; it does not model lane-change constraints or guarantee an accessible entry gap.',
            'Value error is measured against own-policy finite returns without bootstrap; not exact conditional calibration.',
            'Critic conditions on executed neighboring actions; its forecasts are retrospective centralized probes.',
            'One trained checkpoint each; episode time samples and intersections are dependent.',
            'Original failure attribution is valid only for episodes explicitly passing original_metrics_match.'])
    write(study/'report.json',result)
    lines=['# 原模型顺序回放：边界等待、局部阻塞代理与价值偏差','',
        '额外续跑只用于补齐未来标签；下一episode恢复3600秒处策略RNG，不让续跑改变原评测顺序。','',
        '|模型|交通种子|原指标一致|ATT/s|完成数|未完成需求/veh·s|入网等待/veh·s|阻塞绿灯代理/路口·s|',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{r["method"]}|{r["seed"]}|{r["original_metrics_match"]}|{r["ATT"]:.3f}|{r["completed"]}|{r["all_unfinished_vehicle_seconds"]}|{r["pending_vehicle_seconds"]}|{r["blocked_green_junction_seconds"]:.0f}|')
    lines+=['','逐时段40/80步均值偏差、RMSE和省略尾质量见report.json。',
        'CPU版为新诊断协议，不声称复现原GPU轨迹。若CUDA严格回放校验失败，会明确停止并输出差异。',
        '不能由全网pending或平均出口占有率单独确认回溢；代理事件仍需结合路口/相位时序人工核查。']
    (study/'report.md').write_text('\n'.join(lines)+'\n');return result
