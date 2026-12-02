"""Synthetic positive costs ensure rarely-triggered mechanisms have correct gradients."""
import json
import torch
from lab_method import BaseMethod
from models.Unicorn import Unicorn


if __name__ == '__main__':
    torch.set_num_threads(1)
    model = Unicorn([12, 8], 25, 55, 1e-4, 1e-4)
    t, n, phases = 8, 25, 5
    extra = dict(features=torch.zeros(t, 2, n, phases, 40), state=torch.zeros(t, n, 8),
                 costs=torch.full((t, n, 2), 2.))
    for kind in (0, 1, 2):
        method = BaseMethod(); method.cost = kind; method.coefficient = .02
        threshold = model.lab_threshold.clone()
        method.prepare(model, extra, 2)
        assert torch.equal(threshold, model.lab_threshold), 'Threshold changed within batch'
        logits = torch.zeros(t, n, phases, requires_grad=True)
        policy = logits.softmax(-1); ratio = policy[..., 0]/.2
        loss = method.actor_loss(model, policy, ratio); loss.backward()
        assert logits.grad[..., 0].min()>0, 'Positive cost must discourage the costly sampled action'
        assert all(p.grad is None for p in model.actor_network.parameters())
        assert all(p.grad is None for p in model.critic_network.parameters())
        method.after_update(model)
        assert method.stats['cost_head_gradient_norm']>0
    switch = BaseMethod(); switch.switching = True; switch.coefficient = .01
    extra['features'][:, 0, :, 0, 6] = 1
    switch.prepare(model, extra, 2)
    logits = torch.zeros(t, n, phases, requires_grad=True); policy = logits.softmax(-1)
    switch.actor_loss(model, policy, policy[..., 0]/.2).backward()
    assert logits.grad[..., 0].max()<0, 'Switch penalty should favour retaining the known phase'
    print(json.dumps(dict(positive_cost_actor_gradient_direction=True, switch_gradient_direction=True,
        independent_cost_head_no_shared_gradient=True, threshold_frozen_during_PPO=True)))
