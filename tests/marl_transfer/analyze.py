"""Read existing stage results and compare only matched native traffic protocols.

Never trains, evaluates, opens model pickles, or writes to the reused baseline.
Only reports/stage_<until> in the requested transfer study is written.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

METHODS = ('ddfg', 'spectra', 's2q', 'dmcg', 'acac', 'trama')


def read(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def average(values):
    values = [v for v in values if finite(v)]
    return mean(values) if values else None


def numeric_leaves(value, prefix=''):
    result = {}
    if not isinstance(value, dict):
        return result
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else str(key)
        if isinstance(item, dict):
            result.update(numeric_leaves(item, name))
        elif finite(item):
            result[name] = item
    return result


def jsonlines(path, warnings):
    if not path.exists():
        return []
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
        except json.JSONDecodeError:
            warnings.append(f'Ignored incomplete JSON line {path}:{index}.')
    return rows


def _number(row):
    return int(row.get('round', row.get('completed_updates', 0)))


def _signature(report):
    episodes = report.get('episodes', [])
    if not episodes:
        return None
    pairs = []
    for episode in episodes:
        if 'seed' not in episode or not finite(episode.get('simulation_seconds')):
            return None
        pairs.append((int(episode['seed']), float(episode['simulation_seconds'])))
    if len({seed for seed, _ in pairs}) != len(pairs):
        return None
    return sorted(pairs)


def _matches_setting(report, setting):
    signature = _signature(report)
    if signature is None:
        return False
    seeds, duration = setting.get('seeds'), setting.get('max_steps')
    if seeds is None or not finite(duration):
        return False
    return signature == sorted((int(seed), float(duration)) for seed in seeds)


def _valid_att(report):
    episodes = report.get('episodes', [])
    if not episodes or any(not finite(e.get('ATT')) or e['ATT'] <= 0 or
                           not finite(e.get('completed_vehicles')) or e['completed_vehicles'] <= 0 for e in episodes):
        return None
    return mean(e['ATT'] for e in episodes)


def _physical(report, directory):
    traffic = report.get('traffic_diagnostics', [])
    if not traffic and directory is not None:
        traffic = [read(f) for f in sorted((directory / 'traffic').glob('seed_*.json'))]
    aliases = dict(completed=('completed', 'completed_vehicles'), pending=('pending',),
                   inserted_unfinished=('inserted_unfinished',), outstanding=('outstanding',),
                   all_unfinished_vehicle_seconds=('all_unfinished_vehicle_seconds', 'unfinished_vehicle_seconds'),
                   pending_vehicle_seconds=('pending_vehicle_seconds',), teleports=('teleports',),
                   switch_rate=('switch_rate',), simulation_seconds=('simulation_seconds',))
    physical = {}
    for output, keys in aliases.items():
        values = [next((r[k] for k in keys if finite(r.get(k))), None) for r in traffic]
        physical[output] = average(values)
    if physical['completed'] is None:
        physical['completed'] = average([e.get('completed_vehicles') for e in report.get('episodes', [])])
    return physical


def _record(number, report, directory=None, source=None):
    episodes = report.get('episodes', [])
    return dict(round=number, ATT=_valid_att(report), AWT=average([e.get('AWT') for e in episodes]),
                AQL=average([e.get('AQL') for e in episodes]), traffic=_physical(report, directory),
                seed_duration_signature=_signature(report), source=str(source) if source else None,
                metrics=report)


def _history(case, until, baseline, warnings):
    base = case / ('train/validation' if baseline else 'validation')
    pattern = 'update_*' if baseline else 'round_*'
    records = {}
    for directory in sorted(base.glob(pattern)):
        try:
            number = int(directory.name.split('_')[-1])
        except ValueError:
            continue
        path = directory / 'data/metrics.json'
        if number <= until and path.exists():
            records[number] = _record(number, read(path), directory, path)
    # The baseline selector stores reports as well. Read only bounded history;
    # its current best_score/best_update may come from a later running stage.
    selection = base / 'selection.json'
    if baseline and selection.exists():
        for row in read(selection).get('history', []):
            number = _number(row)
            if 0 < number <= until and number not in records and isinstance(row.get('report'), dict):
                records[number] = _record(number, row['report'], base / f'update_{number:08d}', selection)
    if not baseline:
        # Keep incomplete validation rows visible without inventing traffic data.
        for row in jsonlines(case / 'validation.jsonl', warnings):
            number = _number(row)
            if 0 < number <= until and number not in records:
                records[number] = dict(round=number, ATT=None, AWT=None, AQL=None, traffic={},
                                       source=str(case / 'validation.jsonl'), missing_metrics=True, logged=row)
    return [records[k] for k in sorted(records)]


def _diagnostics(rows, baseline=False):
    if not rows:
        return {}
    last_round = max(_number(row) for row in rows)
    tail = [row for row in rows if _number(row) > last_round - 50]
    numbers = [numeric_leaves(row.get('mechanism', {})) if baseline else
               numeric_leaves({k: v for k, v in row.items() if k not in ('round', 'update_in_round', 'updates')}) for row in tail]
    keys = sorted({key for row in numbers for key in row})
    return {key: average([row.get(key) for row in numbers]) for key in keys}


def _baseline_evaluations(case, until):
    study = case.parent.parent
    found = {}
    roots = [study / 'evaluations' / str(until) / case.name,
             case / 'evaluation' / str(until), case / 'evaluations' / str(until)]
    for endpoint, names in [('best', ('best_att', 'best')), ('final', ('final',))]:
        for root in roots:
            for name in names:
                file = root / name / 'data/metrics.json'
                if file.exists():
                    found[endpoint] = _record(until, read(file), file.parent.parent, file)
                    break
            if endpoint in found:
                break
    return found


def _case(case, until, protocol, baseline, warnings):
    marker = case / 'stages' / str(until) / ('complete.json' if baseline else 'summary.json')
    stage = read(marker) if marker.exists() else None
    exact = bool(stage and int(stage.get('completed_updates' if baseline else 'round', -1)) == until)
    # Use only committed rows. An active run can have partial round logs.
    committed = until if exact else 0
    commit_file = case / 'committed.json'
    if not baseline and commit_file.exists():
        committed = max(committed, int(read(commit_file).get('round', 0)))
    for file in (case / 'stages').glob('*/' + ('complete.json' if baseline else 'summary.json')):
        data = read(file)
        committed = max(committed, int(data.get('completed_updates' if baseline else 'round', 0)))
    bound = min(until, committed)
    rows = [row for row in jsonlines(case / 'training.jsonl', warnings) if 0 < _number(row) <= bound]
    history = _history(case, bound, baseline, warnings)
    setting = protocol.get('config', {}).get('validation', {})
    eligible = [r for r in history if r.get('ATT') is not None and _matches_setting(r.get('metrics', {}), setting)]
    best = min(eligible, key=lambda r: (r['ATT'], r['round'])) if eligible else None
    if baseline:
        worker_rows = [w for row in rows for w in row.get('workers', [])]
        simulation = [w.get('simulation_seconds') for w in worker_rows]
        counters = dict(worker_episodes=len(worker_rows), sumo_seconds=sum(v for v in simulation if finite(v)),
                        gradient_updates=len(rows), native_updates=len(rows))
        wall = dict(update_seconds=sum(r.get('update_wall_seconds', 0.) for r in rows),
                    note='Baseline update timing excludes unlogged sampling/validation work.')
        diagnostics = _diagnostics(rows, True)
        evaluations = _baseline_evaluations(case, until)
        sampling = worker_rows
        training_seeds = sorted((int(row['completed_updates']),int(worker),int(item['traffic_seed']))
                                for row in rows for worker,item in zip(row.get('worker_order',[]),row.get('workers',[]))
                                if 'traffic_seed' in item)
    else:
        learners = [r for r in jsonlines(case / 'learner.jsonl', warnings) if 0 < _number(r) <= bound]
        sampling = [r for r in jsonlines(case / 'sampling.jsonl', warnings) if 0 < _number(r) <= bound]
        training_seeds = sorted((int(row['round']),int(row['worker']),int(row['seed'])) for row in sampling
                                if all(k in row for k in ('round','worker','seed')))
        counters = stage.get('counters', {}) if exact else ({k: rows[-1].get(k) for k in
                    ('worker_episodes', 'sumo_seconds', 'gradient_updates')} if rows else {})
        wall = dict(sample_seconds=sum(r.get('sample_seconds', 0.) for r in rows),
                    learn_seconds=sum(r.get('learn_seconds', 0.) for r in rows),
                    note='Sample/learn wall times exclude validation and process startup.')
        diagnostics = _diagnostics(learners)
        evaluations = {}
        for endpoint in ('best', 'final'):
            file = case / 'evaluation' / str(until) / endpoint / 'data/metrics.json'
            if file.exists():
                evaluations[endpoint] = _record(until, read(file), file.parent.parent, file)
    if not exact:
        warnings.append(f'{case.name}: exact stage {until} is pending; bounded existing data are descriptive only.')
    if exact and stage.get('best_round', stage.get('best_update')) is not None and best is not None:
        declared = int(stage.get('best_round', stage.get('best_update')))
        if declared != best['round']:
            warnings.append(f'{case.name}: stage declares best {declared}, bounded matched-protocol reports select {best["round"]}; inspect selection provenance.')
    sample_numeric = [numeric_leaves(row) for row in sampling]
    traffic_keys = ('ATT', 'AWT', 'completed', 'pending', 'inserted_unfinished', 'outstanding',
                    'all_unfinished_vehicle_seconds', 'unfinished_vehicle_seconds', 'pending_vehicle_seconds', 'teleports')
    return dict(case=str(case), status='complete' if exact else 'pending', stage_complete=exact, stage=stage, committed_bound=bound,
                best_round=best['round'] if best else None, best_validation=best, validation_history=history,
                counters=counters, logged_training_rounds=len(rows), wall_time=wall,
                training_traffic_seed_signature=training_seeds,
                selection_rounds=[r['round'] for r in eligible],
                last50_learner_diagnostics=diagnostics, evaluations=evaluations,
                training_traffic_means={k: average([r.get(k) for r in sample_numeric]) for k in traffic_keys},
                excluded_validation_rounds=[r['round'] for r in history if r not in eligible])


def _comparison(candidate, baseline, protocol, stage, baseline_protocol):
    reasons = []
    if protocol.get('smoke'):
        reasons.append('smoke study is ineligible for effectiveness comparison')
    if baseline_protocol.get('smoke'):
        reasons.append('baseline is a smoke study')
    if not candidate['stage_complete']:
        reasons.append('candidate exact endpoint pending')
    if not baseline['stage_complete']:
        reasons.append('baseline exact endpoint pending')
    compatibility = protocol.get('baseline_compatibility', {})
    if compatibility.get('compatible') is not True:
        reasons.append('baseline protocol compatibility is not established')
    if stage!='final' and candidate.get('selection_rounds')!=baseline.get('selection_rounds'):
        reasons.append('validation selection opportunities differ (for example an extra arbitrary endpoint validation)')
    cc, bc = candidate['counters'], baseline['counters']
    cs,bs=candidate.get('training_traffic_seed_signature'),baseline.get('training_traffic_seed_signature')
    if cs and bs and cs!=bs:
        reasons.append('actual per-worker training traffic seed sequences differ')
    if any(cc.get(k) is None or bc.get(k) is None or cc.get(k) != bc.get(k)
           for k in ('worker_episodes', 'sumo_seconds')):
        reasons.append('worker-episode/SUMO-second training budgets differ or are unavailable')
    def failure_status(messages):
        return 'ineligible' if any(not any(word in message for word in ('pending', 'unavailable', 'not established'))
                                   for message in messages) else 'pending'
    result = dict(status=failure_status(reasons), reasons=reasons, stage=stage,
                  training_traffic_seeds_equal=(cs==bs) if cs and bs else None)
    if stage == 'validation':
        left, right = candidate.get('best_validation'), baseline.get('best_validation')
    else:
        left, right = candidate['evaluations'].get(stage), baseline['evaluations'].get(stage)
    if not left or not right:
        result['reasons'].append(f'matching {stage} reports pending')
        return result
    if _signature(left.get('metrics', {})) != _signature(right.get('metrics', {})) or _signature(left.get('metrics', {})) is None:
        result['reasons'].append('seed sets or actual evaluation durations differ or are unavailable')
    setting = protocol.get('config', {}).get('validation' if stage == 'validation' else 'evaluation', {})
    if not _matches_setting(left.get('metrics', {}), setting) or not _matches_setting(right.get('metrics', {}), setting):
        result['reasons'].append('reports do not match frozen requested seeds/duration')
    if left.get('ATT') is None or right.get('ATT') is None:
        result['reasons'].append('positive completed-trip ATT is unavailable in one or more seeds')
    if result['reasons']:
        result['status'] = failure_status(result['reasons'])
        return result
    result.update(status='matched', candidate_round=left['round'], baseline_round=right['round'],
                  ATT_delta=left['ATT'] - right['ATT'], ATT_percent=100 * (left['ATT'] / right['ATT'] - 1),
                  AWT_delta=(left['AWT']-right['AWT']) if left.get('AWT') is not None and right.get('AWT') is not None else None,
                  AQL_delta=(left['AQL']-right['AQL']) if left.get('AQL') is not None and right.get('AQL') is not None else None,
                  completed_delta=left['traffic']['completed'] - right['traffic']['completed'])
    reference = {e['seed']: e for e in right['metrics']['episodes']}
    result['paired_seed_ATT_delta'] = {str(e['seed']): e['ATT'] - reference[e['seed']]['ATT'] for e in left['metrics']['episodes']}
    return result


def _fmt(value):
    return f'{value:.3f}' if finite(value) else '—'


def _markdown(report):
    lines = ['# Traffic transfer stage report', '',
             f'Requested stage: {report["until"]}; training seed: {report.get("training_seed")}; smoke: {report["smoke"]}.', '',
             'Validation values use the best valid report at or before this stage with the frozen validation seeds and duration.', '',
             '| Method | Stage complete | Best round | ATT (s) | AWT (s) | AQL | Completed | Pending | Inserted unfinished | Teleports |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    items = [('unicorn (reused)', report['baseline'])] + list(report['methods'].items())
    for name, item in items:
        record = item.get('best_validation') or {}
        traffic = record.get('traffic', {})
        cells = [name, str(item['stage_complete']), str(item.get('best_round') or '—')]
        cells += [_fmt(record.get(k)) for k in ('ATT', 'AWT', 'AQL')]
        cells += [_fmt(traffic.get(k)) for k in ('completed', 'pending', 'inserted_unfinished', 'teleports')]
        lines.append('|' + '|'.join(cells) + '|')
    lines += ['', '| Method | Unfinished demand vehicle-s | Pending vehicle-s | Worker episodes | Training SUMO-s | Gradient/native updates | Logged wall-s |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, item in items:
        traffic = (item.get('best_validation') or {}).get('traffic', {})
        counters = item['counters']
        wall = sum(v for k, v in item['wall_time'].items() if finite(v))
        lines.append('|' + '|'.join([name, _fmt(traffic.get('all_unfinished_vehicle_seconds')),
            _fmt(traffic.get('pending_vehicle_seconds')), _fmt(counters.get('worker_episodes')),
            _fmt(counters.get('sumo_seconds')), _fmt(counters.get('gradient_updates')), _fmt(wall)]) + '|')
    lines += ['', 'Logged wall times have different coverage; details are in report.json. Missing traffic fields remain unavailable.', '',
              '| Method | Report | Comparison | ATT change (%) | Reason |', '|---|---|---|---:|---|']
    for method, comparisons in report['comparisons'].items():
        for stage, comparison in comparisons.items():
            lines.append('|' + '|'.join([method, stage, comparison['status'], _fmt(comparison.get('ATT_percent')),
                         '; '.join(comparison['reasons']) or 'Matched seeds, duration and sampled training budget']) + '|')
    lines += ['', 'Existing evaluation metrics (no evaluation is launched):', '',
              '| Method | Endpoint | ATT | AWT | AQL | Completed | Pending | Unfinished | Teleports |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, item in items:
        for endpoint, record in item['evaluations'].items():
            traffic = record['traffic']
            cells = [name, endpoint] + [_fmt(record.get(k)) for k in ('ATT', 'AWT', 'AQL')]
            cells += [_fmt(traffic.get(k)) for k in ('completed', 'pending', 'inserted_unfinished', 'teleports')]
            lines.append('|' + '|'.join(cells) + '|')
    for name, item in report['methods'].items():
        lines += ['', f'{name}: mean learner diagnostics over the last 50 committed rounds:', '']
        lines += [f'- {key}: {_fmt(value)}' for key, value in item['last50_learner_diagnostics'].items()] or ['- No diagnostics logged.']
    lines += ['', 'Interpretation limits:', '']
    lines += ['- ' + warning for warning in report['warnings']]
    return '\n'.join(lines) + '\n'


def execute(study, until, methods=None):
    study = Path(study).resolve()
    if until < 1:
        raise ValueError('--until must be positive')
    protocol = read(study / 'protocol.json')
    baseline_case = Path(protocol['baseline_case']).resolve()
    if baseline_case == study or baseline_case in study.parents or study in baseline_case.parents:
        raise ValueError('Transfer study and reused baseline must be separate directories')
    available = [name for name in METHODS if (study / 'cases' / name).is_dir()]
    selected = list(methods) if methods else available
    if not selected or len(set(selected)) != len(selected) or any(name not in METHODS for name in selected):
        raise ValueError('Choose existing methods from: ' + ', '.join(available))
    missing = [name for name in selected if name not in available]
    if missing:
        raise ValueError('Method directories missing: ' + ', '.join(missing))
    warnings = []
    baseline_protocol_file = baseline_case.parent.parent / 'protocol.json'
    baseline_protocol = read(baseline_protocol_file) if baseline_protocol_file.exists() else {}
    baseline = _case(baseline_case, until, protocol, True, warnings)
    candidates = {name: _case(study / 'cases' / name, until, protocol, False, warnings) for name in selected}
    comparisons = {name: {stage: _comparison(item, baseline, protocol, stage, baseline_protocol)
                          for stage in ('validation', 'best', 'final')} for name, item in candidates.items()}
    if protocol.get('smoke'):
        warnings.append('Smoke studies verify execution only and are ineligible for traffic effectiveness comparison.')
    if not baseline_protocol:
        warnings.append('Reused baseline protocol file is unavailable; baseline provenance cannot be fully checked.')
    warnings += ['ATT/AWT cover completed trips only; inspect completed demand, pending demand, unfinished vehicle-seconds and teleports together.',
                 'Validation seeds are development data used for selection; one training seed does not establish generalization or statistical significance.',
                 'Equal worker episodes and SUMO seconds do not imply equal optimizer work or compute cost.',
                 'Methods are traffic adaptations. DDFG/DMCG communicate at execution; S2Q selector execution communicates histories (default evaluation Q0); ACAC changes timing.']
    report = dict(until=until, smoke=bool(protocol.get('smoke')), training_seed=protocol.get('seed'),
                  baseline_case=str(baseline_case), baseline_compatibility=protocol.get('baseline_compatibility'),
                  baseline=baseline, methods=candidates, comparisons=comparisons, warnings=warnings)
    output = study / 'reports' / f'stage_{until}'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (output / 'report.md').write_text(_markdown(report))
    print(output / 'report.md', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--until', type=int, required=True)
    parser.add_argument('--methods', nargs='+', type=str.lower)
    args = parser.parse_args()
    execute(args.study, args.until, args.methods)
