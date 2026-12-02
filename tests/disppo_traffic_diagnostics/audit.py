"""Reconstruct demand-accounting differences from the original CSVs, no simulation."""
import argparse
import collections
import csv
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

from common import FORMAL, HERE, ROOT, SUITE, TRAFFIC_SEEDS, output_path, read, sha, write, low_priority


def accounting_difference(base, candidate):
    """Common deterministic scheduled demand cancels: delta B(t)=A_base(t)-A_new(t)."""
    if len(base) != len(candidate):
        raise ValueError('Different observation horizons')
    db = dc = ab = ac = 0
    pending = inserted = total = 0
    periods = collections.defaultdict(lambda: dict(pending=0, inserted_unfinished=0, total=0))
    previous = 0
    for x, y in zip(base, candidate):
        t = float(x['time_sec'])
        if t != float(y['time_sec']) or t - previous != 1:
            raise ValueError('Paired, consecutive one-second samples are required')
        previous = t
        db += int(x['number_departed_car']); dc += int(y['number_departed_car'])
        ab += int(x['number_arrived_car']); ac += int(y['number_arrived_car'])
        p, i, b = db - dc, (dc - ac) - (db - ab), ab - ac
        if p + i != b:
            raise AssertionError('Vehicle conservation failed')
        pending += p; inserted += i; total += b
        period = f'{int((t-1)//1200)*1200}_{int((t-1)//1200+1)*1200}'
        for k, v in [('pending', p), ('inserted_unfinished', i), ('total', b)]:
            periods[period][k] += v
    return dict(delta_pending_vehicle_seconds=pending, delta_inserted_unfinished_vehicle_seconds=inserted,
                delta_all_unfinished_vehicle_seconds=total, delta_completed=ac-ab,
                delta_pending_at_end=db-dc, periods=dict(periods))


def execute(output):
    import yaml
    low_priority()
    output = output_path(output)
    data, manifest = {}, {}
    routes = []
    configs = {}
    for method, root in FORMAL.items():
        configs[method] = yaml.safe_load((root / 'config.yaml').read_text())
        cfg = configs[method]
        checkpoint = Path(cfg['checkpoint']['path'])
        if sha(checkpoint) != cfg['checkpoint']['sha256']:
            raise ValueError('Original evaluation checkpoint changed')
        metrics = read(root / 'data/metrics.json')
        if cfg['evaluation']['SEEDS'] != TRAFFIC_SEEDS:
            raise ValueError('Unexpected original seed sequence')
        grouped = collections.defaultdict(list)
        path = root / 'data/grid_network_5_5_traffic.csv'
        with path.open() as stream:
            for row in csv.DictReader(stream):
                grouped[int(row['episode'])].append(row)
        data[method] = (metrics, grouped)
        route = root / 'simulation/worker_0/grid_network_5_5/grid_network_5_5_0.rou.xml'
        routes.append(sha(route))
        for node in ET.parse(route).getroot().findall('flow'):
            if 'probability' in node.attrib or 'period' in node.attrib or 'vehsPerHour' not in node.attrib:
                raise ValueError('Demand cancellation requires the archived deterministic-rate flows')
        for f in (path, route, root/'config.yaml', root/'data/metrics.json'):
            manifest[str(f.relative_to(ROOT))] = sha(f)
    if routes[0] != routes[1]:
        raise ValueError('Different demand files: cannot infer pending-time differences')
    rows = []
    for index, seed in enumerate(TRAFFIC_SEEDS):
        b, c = data['baseline'][0]['episodes'][index], data['disppo'][0]['episodes'][index]
        if b['seed'] != seed or c['seed'] != seed:
            raise ValueError('Metric seed/index mismatch')
        row = accounting_difference(data['baseline'][1][index], data['disppo'][1][index])
        if row['delta_completed'] != c['completed_vehicles'] - b['completed_vehicles']:
            raise ValueError('CSV arrivals and metric completion counts disagree')
        row.update(traffic_seed=seed, base_ATT=b['ATT'], disppo_ATT=c['ATT'], delta_ATT=c['ATT']-b['ATT'])
        rows.append(row)
    result = dict(status='accounting_complete_not_causal_spillback_diagnosis', inputs=manifest,
        checkpoints={m: c['checkpoint'] for m,c in configs.items()}, rows=rows,
        means={k: statistics.mean(x[k] for x in rows) for k in rows[0] if k.startswith('delta_')},
        tradeoff_seeds=[x['traffic_seed'] for x in rows if x['delta_ATT']<0 and x['delta_all_unfinished_vehicle_seconds']>0],
        existing_scalar_td_control={'report': str(SUITE/'report.md'), 'sha256': sha(SUITE/'report.md'),
             'note': 'Completed 400-update three-arm control already exists; do not retrain it automatically.'},
        limits=['Common scheduled demand cancels only in paired differences; no absolute backlog reconstructed here.',
                'Inserted-not-arrived includes temporarily teleported vehicles; lane vehicle counts are not a substitute.',
                'Arrival counters use simulation-step boundaries, not an integral reconstructed from completed trip durations.',
                'One trained model each. Original sequential RNG protocol; a bad seed label is not an invariant hard-demand scenario.',
                'Global traffic CSV does not identify receiving capacity, action-level spillback or causal credit.'])
    write(output/'report.json', result)
    lines = ['# 原始2500轮模型：需求完成与边界等待核算', '',
        '只读原始输出；没有 SUMO、Ray、CUDA 或策略更新。正数表示 DisPPO 更差。', '',
        '|交通种子|ΔATT/s|Δ完成数|Δ入网等待/veh·s|Δ已入网未完成/veh·s|Δ全需求未完成/veh·s|',
        '|---|---:|---:|---:|---:|---:|']
    for x in rows:
        lines.append(f"|{x['traffic_seed']}|{x['delta_ATT']:.3f}|{x['delta_completed']}|{x['delta_pending_vehicle_seconds']}|{x['delta_inserted_unfinished_vehicle_seconds']}|{x['delta_all_unfinished_vehicle_seconds']}|")
    lines += ['', '均值：'+str(result['means']), '',
        'ATT改善但全需求时间退化的种子：'+str(result['tradeoff_seeds']), '',
        '需求文件相同且为固定速率流，采用 ΔB(t)=A_baseline(t)−A_disppo(t)；',
        'Δpending(t)=D_baseline(t)−D_disppo(t)。两项使用累计计数，不能对逐秒到达增量直接积分代替。',
        '这验证了等待转移的核算现象，不证明某条车道发生回溢。', '',
        '已完成的标量TD(λ)对照见 tests/disppo_suite/results/grid5x5_400/report.md。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print('[Audit]', result['means'], flush=True)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/audit')
    execute(p.parse_args().output)
