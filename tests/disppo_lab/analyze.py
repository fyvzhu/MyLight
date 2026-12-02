"""Lightweight report: performance, demand conservation and mechanism activation."""
import argparse
import math
from pathlib import Path
import statistics as stats
from lab_common import HERE, read, write


def mean(xs): return stats.mean(xs) if xs else None


def execute(study, until):
    study = Path(study).resolve(); p = read(study/'protocol.json')
    cases = {}; warnings = []
    for case in sorted((study/'cases').iterdir()):
        stage = case/'stages'/str(until)/'complete.json'
        if not stage.exists(): continue
        s = read(stage)
        val = case/'train/validation'/f"update_{s['best_update']:08d}"/'data/metrics.json' if s['best_update'] else None
        best = read(val) if val and val.exists() else None
        row = dict(completed_updates=s['completed_updates'], best_update=s['best_update'], validation_ATT=s['best_score'])
        if best:
            episodes = best['episodes']
            row['validation_seeds'] = [e['seed'] for e in episodes]
            row['validation_completed'] = mean([e['completed_vehicles'] for e in episodes])
            row['validation_worst20_ATT'] = mean(sorted([e['ATT'] for e in episodes], reverse=True)[:max(1, math.ceil(len(episodes)*.2))])
            row['paired_validation_rows'] = episodes
            traffic = val.parent.parent/'traffic'
            phys = [read(f) for f in sorted(traffic.glob('seed_*.json'))]
            row['traffic'] = {k:mean([x[k] for x in phys]) for k in ('all_unfinished_vehicle_seconds',
                'pending_vehicle_seconds', 'outstanding', 'teleports', 'entry_tail_rate', 'switch_rate')} if phys else {}
        rows = [__import__('json').loads(line) for line in (case/'training.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['completed_updates']<=until]
        tail = rows[-min(50, len(rows)):]
        keys = sorted({k for r in tail for k in r['mechanism']})
        row['last50_mechanism'] = {k:mean([r['mechanism'][k] for r in tail if k in r['mechanism']]) for k in keys}
        row['tail_activation_zero'] = bool(case.name=='c6' and row['last50_mechanism'].get('tail_exceedance_rate')==0)
        if row['tail_activation_zero']: warnings.append('C6 has no tail exceedances in its last 50 updates: no evidence its intended mechanism activated.')
        row['training_updates_logged'] = len(rows)
        row['evaluations'] = {}
        for endpoint in ('best_att', 'final'):
            evaluation = study/'evaluations'/str(until)/case.name/endpoint/'data/metrics.json'
            if evaluation.exists():
                part = read(evaluation)
                physical = [read(f) for f in sorted((evaluation.parent.parent/'traffic').glob('seed_*.json'))]
                row['evaluations'][endpoint] = dict(report=part,
                    device=read(evaluation.parent.parent/'complete.json')['device'],
                    completed=mean([e['completed_vehicles'] for e in part['episodes']]),
                    traffic={k:mean([x[k] for x in physical]) for k in ('all_unfinished_vehicle_seconds',
                            'pending_vehicle_seconds', 'outstanding', 'teleports')} if physical else {})
        cases[case.name] = row
    comparisons = {}
    baseline = cases.get('unicorn')
    if baseline and baseline.get('validation_ATT'):
        ref = {e['seed']:e for e in baseline.get('paired_validation_rows', [])}
        for name, row in cases.items():
            if row.get('validation_ATT') is None: continue
            pairs = [(e, ref[e['seed']]) for e in row.get('paired_validation_rows', []) if e['seed'] in ref]
            comparisons[name] = dict(validation_ATT_relative=row['validation_ATT']/baseline['validation_ATT']-1,
                completed_change=row['validation_completed']-baseline['validation_completed'],
                traffic_seed_ATT_deltas={str(e['seed']):e['ATT']-r['ATT'] for e,r in pairs},
                all_unfinished_vehicle_seconds_change=row.get('traffic', {}).get('all_unfinished_vehicle_seconds', 0)-baseline.get('traffic', {}).get('all_unfinished_vehicle_seconds', 0))
    report = dict(protocol=p, until=until, cases=cases, comparisons=comparisons, warnings=warnings,
                  interpretation='Validation comparisons are development evidence. No automatic promotion, p-value or superiority claim. Check held-out performance and multiple training seeds.')
    output = study/'reports'/str(until); write(output/'report.json', report)
    lines = ['# Unicorn + DisPPO development screen', '', f'Updates: {until}; smoke: {p["smoke"]}; training seed: {p["seed"]}', '',
        '|Method|Best update|Validation ATT|Completed|Worst 20% ATT|Outstanding vehicle-seconds|Pending vehicle-seconds|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def fmt(x): return '—' if x is None else f'{x:.3f}'
    for name, r in cases.items():
        t = r.get('traffic', {})
        lines.append('|'+ '|'.join([name, str(r['best_update']), fmt(r.get('validation_ATT')),
            fmt(r.get('validation_completed')), fmt(r.get('validation_worst20_ATT')),
            fmt(t.get('all_unfinished_vehicle_seconds')), fmt(t.get('pending_vehicle_seconds'))])+'|')
    lines += ['', 'Validation is used for development and checkpoint selection. It is not an independent final test.', '',
        'Mechanism losses, gradients, activation, per-seed rows and held-out reports are in report.json.',
        'Receiving tails are decision-sampled proxies; max wait is clipped at 600 seconds in state features.',
        'Compare ATT together with completed demand, source waiting, outstanding demand and teleports.',
        'Eight cases × 300 updates = 2400 updates plus 480 full validation episodes under the current protocol.']
    if any(r['evaluations'] for r in cases.values()):
        lines += ['', '## Separate evaluation', '',
            '|Method|Endpoint|Device|ATT|AWT|Completed|Outstanding vehicle-seconds|Pending vehicle-seconds|',
            '|---|---|---|---:|---:|---:|---:|---:|']
        for name, row in cases.items():
            for endpoint, e in row['evaluations'].items():
                aggregate = e['report']['aggregate']; traffic = e['traffic']
                lines.append('|'+ '|'.join([name, endpoint, e['device'], fmt(aggregate['ATT']['mean']),
                    fmt(aggregate['AWT']['mean']), fmt(e['completed']), fmt(traffic.get('all_unfinished_vehicle_seconds')),
                    fmt(traffic.get('pending_vehicle_seconds'))])+'|')
        lines += ['', 'These are the configured historical evaluation scenarios; reserve new scenarios for final confirmation.']
    lines += ['', *warnings]
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(output/'report.md')
    return report


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--study', type=Path, default=HERE/'results/screen_v2'); a.add_argument('--until', type=int, default=300)
    args = a.parse_args(); execute(args.study, args.until)
