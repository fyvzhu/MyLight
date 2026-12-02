"""Frozen-trajectory tests: no environment steps and no model updates."""
import numpy as np
import torch

CHANNELS = (1, 2, 3, 4, 5, 6)
CHANNEL_NAMES = ('incoming_stopped', 'outgoing_stopped', 'incoming_moving',
                 'outgoing_moving', 'incoming_occupancy', 'outgoing_occupancy')


def selected(array, actions):
    return np.take_along_axis(array, actions[..., None, None], axis=-2).squeeze(-2)


def ridge_predict(train_x, train_y, test_x, alpha=1.):
    """All normalization statistics come from the training episode only."""
    x, y, test = [np.asarray(v, dtype=np.float64) for v in (train_x, train_y, test_x)]
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    x, test = (x-mean)/scale, (test-mean)/scale
    x = np.column_stack((x, np.ones(len(x))))
    test = np.column_stack((test, np.ones(len(test))))
    penalty = np.eye(x.shape[1])*alpha
    penalty[-1, -1] = 0
    return test @ np.linalg.solve(x.T @ x + penalty, x.T @ y)


def errors(prediction, target):
    residual = np.asarray(prediction)-target
    mse = np.mean(residual**2, axis=0)
    variance = np.var(target, axis=0)
    return dict(rmse=np.sqrt(mse).tolist(), mae=np.mean(abs(residual), axis=0).tolist(),
                r_squared=np.where(variance > 1e-12, 1-mse/np.maximum(variance, 1e-12), np.nan).tolist())


def json_finite(value):
    """Undefined R2/AUC is null, never a silent NaN in report files."""
    if isinstance(value, dict):
        return {k: json_finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def auc_score(labels, scores):
    labels, scores = np.asarray(labels, bool).ravel(), np.asarray(scores).ravel()
    positive, negative = int(labels.sum()), int((~labels).sum())
    if not min(positive, negative):
        return None
    # Average ranks for ties. Mann-Whitney form of ROC AUC.
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], len(order)]
    ranks = np.empty(len(order), float)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start+1+end)*.5
    return float((ranks[labels].sum()-positive*(positive+1)/2)/(positive*negative))


def future_pair(values, horizon, step_seconds=15):
    if horizon <= 0 or horizon % step_seconds:
        raise ValueError('Horizon must be a positive multiple of the decision interval')
    offset = horizon//step_seconds
    if offset > len(values['obs']):
        raise ValueError('Episode shorter than horizon')
    length = len(values['obs'])-offset+1
    # next_obs[t] is o_(t+1); offset=1 -> next_obs[0], offset=4 -> next_obs[3].
    return values['obs'][:length], values['next_obs'][offset-1:], length


def features(actor, values):
    from support import old_mechanism
    old = old_mechanism()
    obs, phase, attrs, actions = [torch.as_tensor(values[k]) for k in ('obs', 'phase', 'attrs', 'actions')]
    with torch.no_grad():
        mu = old.selected_mu(actor, obs, phase, attrs, actions).numpy()
    control = np.concatenate((selected(values['phase'], values['actions']),
                              selected(values['attrs'], values['actions'])), axis=-1)
    raw = np.concatenate((values['obs'].reshape(*actions.shape, -1), control), axis=-1)
    return dict(isr_mu=mu, phase_topology=control, raw_observation=raw,
                raw_plus_isr=np.concatenate((raw, mu), axis=-1))


def traffic_probes(actor, episodes, horizons=(15, 30, 60), step_seconds=15):
    """Per-movement labels retain directional variation, with no unique-count claims."""
    encoded = [features(actor, v) for v in episodes]
    result = {}
    for horizon in horizons:
        pairs = [future_pair(v, horizon, step_seconds) for v in episodes]
        current = [a[..., list(CHANNELS)] for a, _, _ in pairs]
        future = [b[..., list(CHANNELS)] for _, b, _ in pairs]
        delta = [b-a for a, b in zip(current, future)]
        shape = future[1].shape
        # Fit all movement/channel targets jointly, report each movement separately.
        target = [v.reshape(-1, v.shape[-2]*v.shape[-1]) for v in delta]
        predictions = dict(persistence=np.zeros_like(target[1]))
        for name in encoded[0]:
            x = [e[name][:p[2]].reshape(-1, e[name].shape[-1]) for e, p in zip(encoded, pairs)]
            predictions[name] = ridge_predict(x[0], target[0], x[1])
        horizon_result = {}
        event_train = (future[0][..., -1] >= .8).astype(float).reshape(len(target[0]), -1)
        event_test = (future[1][..., -1] >= .8).astype(float)
        for name, predicted_delta in predictions.items():
            level = (predicted_delta.reshape(shape)+current[1])
            residual = level-future[1]
            channel_mse = np.mean(residual**2, axis=(0, 1, 2))
            label_mse = np.mean(residual**2, axis=(0, 1))
            delta_error = errors(predicted_delta, target[1])
            if name == 'persistence':
                probabilities = (current[1][..., -1] >= .8).astype(float)
            else:
                x = [e[name][:p[2]].reshape(-1, e[name].shape[-1]) for e, p in zip(encoded, pairs)]
                probabilities = ridge_predict(x[0], event_train, x[1]).clip(0, 1).reshape(event_test.shape)
            horizon_result[name] = dict(
                channel_rmse=dict(zip(CHANNEL_NAMES, np.sqrt(channel_mse).tolist())),
                movement_channel_rmse=np.sqrt(label_mse).tolist(),
                delta_metrics=delta_error,
                high_outgoing_occupancy_proxy=dict(threshold=.8, prevalence=float(event_test.mean()),
                    positive_count=int(event_test.sum()), sample_count=int(event_test.size),
                    status='evaluable' if 0<event_test.sum()<event_test.size else 'insufficient_event_classes',
                    brier=float(np.mean((probabilities-event_test)**2)),
                    roc_auc=auc_score(event_test, probabilities)))
        prevalence = float(event_train.mean())
        result[str(horizon)] = dict(methods=horizon_result, train_transitions=len(target[0]),
            test_transitions=len(target[1]), event_train_prevalence=prevalence,
            event_constant_prevalence_brier=float(np.mean((prevalence-event_test)**2)))
    return json_finite(result)


def actor_policy(actor, values, mode='native', seed=421):
    """Intervene only at the policy MLP input; preserve UTR, sigma and the RNG draws."""
    if mode not in ('native', 'mean', 'zero', 'noise_only'):
        raise ValueError(mode)
    captured = {}
    def mean_hook(module, inputs, output):
        captured['mu'] = output
    def policy_hook(module, inputs):
        x = inputs[0]
        d = actor.vae_hidden_dim
        z = x[..., -d:]
        replacement = dict(mean=captured['mu'], zero=torch.zeros_like(z),
                           noise_only=z-captured['mu'])
        if mode != 'native':
            return (torch.cat((x[..., :-d], replacement[mode]), dim=-1),)
    handles = [actor.linear_mean.register_forward_hook(mean_hook),
               actor.policy_layer.register_forward_pre_hook(policy_hook)]
    device = next(actor.parameters()).device
    tensors = [torch.as_tensor(values[k], device=device) for k in ('obs', 'phase', 'attrs', 'mask')]
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            # torch.manual_seed also seeds EVERY CUDA generator, even for a CPU
            # Actor. Seed only generators covered by this fork context.
            torch.random.default_generator.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.default_generators[device.index or 0].manual_seed(seed)
            with torch.no_grad():
                pi, _, _, mu, logvar = actor(*tensors, None, 1)
    finally:
        for h in handles:
            h.remove()
    return pi.cpu(), mu.cpu(), logvar.cpu()


def policy_distance(reference, changed):
    p, q = reference.double(), changed.double()
    midpoint = (p+q)*.5
    kl = lambda a, b: (a*(a.clamp_min(1e-30).log()-b.clamp_min(1e-30).log())).sum(-1)
    tv = .5*(p-q).abs().sum(-1)
    return dict(mean_total_variation=float(tv.mean()), max_total_variation=float(tv.max()),
                mean_js_divergence=float((.5*kl(p,midpoint)+.5*kl(q,midpoint)).mean()),
                argmax_flip_fraction=float((p.argmax(-1)!=q.argmax(-1)).double().mean()))


def sensitivity(actor, episodes):
    from support import old_mechanism
    old = old_mechanism()
    rows = []
    for episode, values in enumerate(episodes):
        for rng_seed in (421, 422, 423):
            pi, mu, logvar = actor_policy(actor, values, seed=rng_seed)
            actions = torch.as_tensor(values['actions'])
            chosen_mu, chosen_logvar = old.select_phase(mu, actions), old.select_phase(logvar, actions)
            stats = old.representation_stats(chosen_mu, chosen_logvar)
            row = dict(episode=episode, policy_noise_seed=rng_seed, posterior=stats, interventions={})
            for mode in ('mean', 'zero', 'noise_only'):
                changed, _, _ = actor_policy(actor, values, mode, rng_seed)
                row['interventions'][mode] = policy_distance(pi, changed)
            # This ratio describes scale only, not a calibrated uncertainty estimate.
            row['posterior']['mu_rms_over_sigma_rms'] = float(
                chosen_mu.square().mean().sqrt() / chosen_logvar.exp().mean().sqrt())
            rows.append(row)
    return rows
