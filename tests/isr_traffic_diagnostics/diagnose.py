"""Run short, read-only ISR diagnostics using existing frozen checkpoints/data."""
import argparse
import os
from pathlib import Path
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

from support import (HERE, ROOT, DEFAULT_STUDY, configure, digest, inventory,
                     load_episodes, load_model, read_json, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--until', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--kinds', nargs='+', choices=('final', 'best_att'), default=['final', 'best_att'])
    parser.add_argument('--methods', nargs='+', choices=('baseline', 'isr_one_step', 'isr_td'),
                        default=['baseline', 'isr_one_step', 'isr_td'])
    parser.add_argument('--output', type=Path, default=HERE/'results/diagnostics')
    args = parser.parse_args()
    before, started = inventory(ROOT), time.monotonic()
    study = args.previous_study.resolve()
    configure(study)
    import torch
    torch.set_num_threads(1)
    from diagnostics import sensitivity, traffic_probes
    episodes, data_id = load_episodes(study, args.seed, args.until)
    rows = []
    for method in args.methods:
        for kind in args.kinds:
            print(f'[Diagnostic] {method}/{kind}: posterior, policy, 15/30/60s traffic probes', flush=True)
            model, path = load_model(study, method, args.seed, args.until, kind)
            rows.append(dict(method=method, checkpoint_kind=kind, checkpoint=str(path),
                             checkpoint_sha256=digest(path), sensitivity=sensitivity(model.actor_network, episodes),
                             probes=traffic_probes(model.actor_network, episodes)))
    if inventory(ROOT) != before:
        raise RuntimeError('Production inputs changed during diagnostics')
    result = dict(version=1, previous_study=str(study), training_seed=args.seed, budget=args.until,
        data=data_id, split='whole episode: first train, second test; shared baseline-policy trajectories',
        label_contract='V1 channels 1..6 in native normalized units, per movement; duplicate lanes possible; '
                       'occupancy>=0.8 is a proxy, not confirmed spillback; no arrival/discharge labels',
        sensitivity_contract='frozen-state sensitivity, not closed-loop traffic or retrained ablation',
        probes_contract='fixed ridge alpha=1; train-only normalization; deltas from current state; no future actions as inputs',
        rows=rows, production_inputs_unchanged=True, wall_seconds=time.monotonic()-started)
    write_json(args.output/'report.json', result)
    lines = ['# ISR traffic diagnostics', '',
        'Frozen-state sensitivity and whole-episode probes; no training and no new simulation.', '',
        '| Method | Checkpoint | KL/vector | μ/σ RMS | TV: remove μ, preserve noise | 15s incoming stopped RMSE (ISR / raw / persistence) |',
        '|---|---|---:|---:|---:|---|']
    from statistics import mean
    for row in rows:
        sensitivity_rows = row['sensitivity']
        p = row['probes']['15']['methods']
        label = 'incoming_stopped'
        lines.append(f'| {row["method"]} | {row["checkpoint_kind"]} | '
            f'{mean(r["posterior"]["kl_mean"] for r in sensitivity_rows):.3g} | '
            f'{mean(r["posterior"]["mu_rms_over_sigma_rms"] for r in sensitivity_rows):.3g} | '
            f'{mean(r["interventions"]["noise_only"]["mean_total_variation"] for r in sensitivity_rows):.3g} | '
            + ' / '.join(f'{p[k]["channel_rmse"][label]:.5f}' for k in ('isr_mu','raw_observation','persistence'))+' |')
    lines += ['', 'Read report.json for 15/30/60s per-movement metrics, raw+ISR incremental probes, '
              'event prevalence/Brier/AUC, all intervention modes and individual RNG seeds.', '',
              'Labels are movement detector proxies; they are not AQL, unique queue counts, discharge or arrival rates.',
              'The event is outgoing occupancy >=0.8, not confirmed spillback. No counterfactual action rankings are claimed.',
              'Posterior proximity alone does not prove branch uselessness. Frozen-state interventions do not replace retraining.',
              'Only two traffic episodes and one training seed: diagnostic evidence, not a final performance claim.', '',
              f'Production inputs unchanged: True. Wall seconds: {result["wall_seconds"]:.1f}.']
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[Complete] {args.output}/report.md ({result["wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
