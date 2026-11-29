"""Summarize all three endpoints, pairing traffic seeds within each training seed."""
import argparse
import csv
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
                                              if baseline[k] else None for k in METRICS}})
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
            stats = {k: {'mean': mean(r[k] for r in group),
                         'training_seed_std': stdev(r[k] for r in group) if len(group) > 1 else None}
                     for k in METRICS}
            aggregate[endpoint][method] = stats
            values = []
            for k in ('ATT', 'AWT', 'AQL', 'Queue Length', 'Trip Completion Rate'):
                value = stats[k]
                values.append(f"{value['mean']:.4f}" +
                              (f" ± {value['training_seed_std']:.4f}" if value['training_seed_std'] is not None else ''))
            lines.append('| ' + method + f' | {len(group)} | ' + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['best_queue 缺失表示没有模型满足全部验证种子的完成流率约束。',
              '本表保留全部方法，结果不会按测试成绩筛选。', '']
    output = study / 'reports' / f'stage_{stage}' / split
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.md').write_text('\n'.join(lines))
    write(output / 'summary.json', {'split': split, 'calibrated_weights': protocol['calibrated_weights'], 'aggregate': aggregate, 'runs': rows,
          'paired_percent_changes': paired, 'per_traffic_seed': episodes, 'missing': missing})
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
