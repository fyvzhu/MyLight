def forward(network, batch):
    """Expose the exact original scalar sum without mean-rounding or a new forward."""
    phases = []
    hook = network.critic_network.value_layer[2].register_forward_hook(
        lambda module, inputs, value: phases.append(value))
    b = batch['buffers']
    try:
        result = network.forward_v(b[0], b[4], b[5], b[3], None, b[7], 1)
    finally:
        hook.remove()
    scalar = phases[0].reshape(*b[3].shape).masked_fill(b[3].bool(), 0).sum(-1)
    return scalar, result


def losses(network, batch, kind, eta=0., kappa=1.):
    import torch
    from torch.nn import functional as F
    from disppo import quantile_huber_loss
    from parameters import NETWORK_PARAMS as P
    value, (q, _, prediction, mu, logvar) = forward(network, batch)
    b = batch['buffers']
    if kind == 'C3':
        raw_value = quantile_huber_loss(q, batch['qtarget'], batch['old_q'], kappa=kappa,
                                       value_clip=None)
    elif kind == 'C1':
        raw_value = (value - batch['td_lambda']).square().mean()
    elif kind == 'C2':
        raw_value = F.huber_loss(value, batch['reference'], delta=kappa)
    else:
        raw_value = (value - batch['reference']).square().mean()
    value_loss = P.VL_FACTOR * raw_value
    if kind == 'hybrid' and eta:
        targets = batch['reference'].unsqueeze(-1).expand_as(q)
        value_loss = value_loss + eta * quantile_huber_loss(q, targets, batch['old_q'], kappa=kappa)
    actions = b[1].unsqueeze(-1).unsqueeze(-1)
    prediction = prediction.gather(2, actions.expand(-1, -1, 1, prediction.size(-1))).reshape(
        prediction.size(0), prediction.size(1), -1)
    mu = mu.gather(2, actions.expand(-1, -1, 1, mu.size(-1))).reshape(mu.size(0), mu.size(1), -1)
    logvar = logvar.gather(2, actions.expand(-1, -1, 1, logvar.size(-1))).reshape(logvar.size(0), logvar.size(1), -1)
    vae = (b[6].reshape(prediction.shape) - prediction).square().mean() - .5 * (
        1 + logvar - mu.square() - logvar.exp()).sum()
    features = mu.reshape(mu.size(0), 1, -1, network.critic_network.vae_hidden_dim)
    t, meta, agents, dim = features.shape
    if t > P.CONTRASTIVE_BATCH:
        features = features[torch.randperm(t)[:P.CONTRASTIVE_BATCH]]
        t = P.CONTRASTIVE_BATCH
    features = features.permute(1, 2, 0, 3).reshape(meta, agents * t, dim)
    contrastive = 0
    for feature in features:
        shuffled = feature.reshape(agents, t, dim).clone()
        for agent in range(agents):
            order = torch.randperm(t)
            shuffled[agent] = feature.reshape(agents, t, dim)[agent, order]
        shuffled = shuffled.reshape(agents * t, dim)
        feature = F.normalize(feature, p=2, dim=1)
        shuffled = F.normalize(shuffled, p=2, dim=1)
        positive = (feature * shuffled).sum(1)
        negative = feature @ shuffled.T
        negative.masked_fill_(torch.eye(agents * t).bool(), -float('inf'))
        logits = torch.cat((positive[:, None], negative), 1) / P.CONTRASTIVE_TEMP
        contrastive = contrastive + F.cross_entropy(logits, torch.zeros(agents * t, dtype=torch.long))
    parts = {'value': value_loss, 'vae': P.PL_FACTOR * vae,
             'contrastive': P.CL_FACTOR * contrastive}
    parts['total'] = sum(parts.values())
    return parts, {'value': value, 'quantiles': q, 'raw_value_loss': raw_value}
