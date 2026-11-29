"""Summarize all three endpoints, pairing traffic seeds within each training seed."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

from study_common import ENDPOINTS, METHODS, read, sha, write

METRICS = ('ATT', 'AWT', 'AQL', 'Queue Length', 'Speed', 'Intersection Delay',
           'Trip Completion Rate', 'Trip Delay')


def analyze(study, stage=100, split='validation'):
    study = Path(study)
    protocol = read(study / 'protocol.json')
    rows, episodes, missing = [], [], []
    for seed in protocol['training_seeds']:
        for method in METHODS:
            case = study / 'cases' / f'{method}_seed_{seed}'
            for endpoint in ENDPOINTS:
                target = case / 'stages' / str(stage)
                path = target / 'evaluation' / split / endpoint / 'data/metrics.json'
                if not path.exists():
                    missing.append({'method': method, 'seed': seed, 'endpoint': endpoint})
                    continue
                report = read(path)
                weights = target / 'endpoints' / f'{endpoint}.pkl'
                if report['comparison']['checkpoint_sha256'] != sha(weights):
                    raise ValueError(f'Evaluation/model hash mismatch: {path}')
                if [r['seed'] for r in report['episodes']] != protocol['base_config']['validation' if split == 'validation' else 'evaluation']['seeds']:
                    raise ValueError('Evaluation seeds differ from protocol')
                selected = read(target / 'selection.json')['endpoints'][endpoint]
                row = {'method': method, 'training_seed': seed, 'endpoint': endpoint,
                       'update': selected['update'],
                       **{k: report['aggregate'][k]['mean'] for k in METRICS}}
                rows.append(row)
                episodes.extend({'method': method, 'training_seed': seed, 'endpoint': endpoint,
                                 **r} for r in report['episodes'])
    paired = []
    for row in rows:
        baseline = next((r for r in rows if r['method'] == 'baseline'
                         and r['training_seed'] == row['training_seed']
                         and r['endpoint'] == row['endpoint']), None)
        if baseline is not None and row['method'] != 'baseline':
            paired.append({k: row[k] for k in ('method', 'training_seed', 'endpoint')} |
                          {'percent_change': {k: 100 * (row[k] / baseline[k] - 1)
                                              if baseline[k] and row[k] is not None else None for k in METRICS}})
    aggregate = {}
    lines = [f'# 四组 DisPPO 对照，第 {stage}/{protocol["updates"]} 轮，{split}', '',
        '基线采用当前 centered_std_v1。final 为主结果，两种验证选模为次要结果。',
        '标准差按独立训练种子计算。交通种子仅用于同一模型的配对评测。',
        'validation 是开发集，也用于选模；test 是显式请求才评测的保留集。', '']
    for endpoint in ENDPOINTS:
        lines += [f'## {endpoint}', '', '| 方法 | 训练次数 | ATT | AWT | AQL | Queue Length | 完成流率 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        aggregate[endpoint] = {}
        for method in METHODS:
            group = [row for row in rows if row['method'] == method and row['endpoint'] == endpoint]
            if not group:
                lines.append(f'| {method} | 0 | — | — | — | — | — |')
                continue
            stats = {}
            for k in METRICS:
                valid = [r[k] for r in group if r[k] is not None and math.isfinite(r[k])]
                stats[k] = {'mean': mean(valid) if valid else None,
                            'training_seed_std': stdev(valid) if len(valid) > 1 else None,
                            'valid_training_runs': len(valid), 'total_training_runs': len(group)}
            aggregate[endpoint][method] = stats
            values = []
            for k in ('ATT', 'AWT', 'AQL', 'Queue Length', 'Trip Completion Rate'):
                value = stats[k]
                values.append('—' if value['mean'] is None else f"{value['mean']:.4f}" +
                              (f" ± {value['training_seed_std']:.4f}" if value['training_seed_std'] is not None else ''))
            lines.append('| ' + method + f' | {len(group)} | ' + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['best_att 缺失表示没有有效 ATT 验证模型；best_queue 缺失表示没有模型满足完成流率约束。',
              '无有效行程的指标显示缺失，不按零处理；各指标有效训练次数见 summary.json。',
              '本表保留全部方法，结果不会按测试成绩筛选。', '']
    output = study / 'reports' / f'stage_{stage}' / split
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.md').write_text('\n'.join(lines))
    history, gradients = [], {}
    for name in protocol['cases']:
        case = study / name
        config = read(case / 'config.json')
        experiment = read(case / 'experiment.json')
        rewards = case / 'train/convergence/training_rewards.jsonl'
        auxiliary = case / 'hybrid_losses.jsonl'
        aux_rows = [json.loads(line) for line in auxiliary.read_text().splitlines()[:stage]] if auxiliary.exists() else []
        durations = {}
        log = case / 'train.log'
        if log.exists():
            for match in re.finditer(r'\[PPO\] update=(\d+) finished in ([0-9.]+)s', log.read_text()):
                durations[int(match[1])] = float(match[2])
        if rewards.exists():
            for line in rewards.read_text().splitlines():
                row = json.loads(line)
                update = row['completed_updates']
                if update > stage:
                    continue
                aux = aux_rows[update-1] if update <= len(aux_rows) else {}
                history.append({'method': experiment['method'], 'training_seed': config['training']['seed'],
                    'update': update, 'reward': row['reward'], 'ppo_seconds': durations.get(update),
                    'scalar_mse': aux.get('mse'), 'quantile_loss': aux.get('quantile'),
                    'eta': aux.get('eta'), 'weighted_quantile_loss': aux.get('weighted_quantile')})
        events = case / 'train/tensorboard'
        if events.exists():
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            accumulator = EventAccumulator(str(events)).Reload()
            gradients[case.name] = {tag: [{'update': row.step, 'value': row.value}
                                         for row in accumulator.Scalars(tag) if row.step <= stage]
                                    for tag in accumulator.Tags()['scalars'] if 'Grad Norm' in tag}
    write(output / 'summary.json', {'split': split, 'calibrated_weights': protocol['calibrated_weights'], 'aggregate': aggregate, 'runs': rows,
          'training_history': history, 'gradient_norms_summary_windows': gradients,
          'paired_percent_changes': paired, 'per_traffic_seed': episodes, 'missing': missing})
    if history:
        with (output / 'training_history.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    if rows:
        with (output / 'metrics.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Report:', output / 'report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=Path)
    parser.add_argument('--until', type=int, default=100)
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    args = parser.parse_args()
    analyze(args.study, args.until, args.split)
