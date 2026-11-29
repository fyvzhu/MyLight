"""Focused numerical review of the four production mechanisms; read-only."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from aes import AdaptiveEntropy, DEFAULT_CONFIG
from disppo import distributional_gae, quantile_huber_loss
from ppo_clipping import categorical_bounds, KL_BUDGET
from common import write


def author_disppo_check():
    path = ROOT.parent / '参考代码/Disppo-main/verl/trainer/ppo/core_algos.py'

    def masked_mean(value, mask):
        return (value * mask).sum() / mask.sum()

    def whiten(value, mask):
        centered = value - masked_mean(value, mask)
        variance = (centered.square() * mask).sum() / (mask.sum() - 1)
        return centered * torch.rsqrt(variance + 1e-8)

    operations = types.SimpleNamespace(masked_mean=masked_mean, masked_whiten=whiten,
        clip_by_value=lambda x, lo, hi: torch.maximum(torch.minimum(x, hi), lo),
        huber_loss=lambda x, k: torch.where(x.abs() <= k, .5*x*x, k*(x.abs()-.5*k)))
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
                'compute_distributional_gae_advantage_return', 'compute_quantile_value_loss'):
            node.decorator_list = []
            nodes.append(node)
    scope = {'torch': torch, 'math': math, 'verl_F': operations,
             'agg_loss': lambda x, mask, mode: masked_mean(x, mask)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), scope)
    torch.manual_seed(91)
    quantiles = torch.sort(torch.randn(9, 3, 17), dim=-1).values
    rewards = -torch.rand(9, 3)
    advantage, target = distributional_gae(rewards, quantiles, torch.zeros_like(quantiles[-1]), .95, .95)
    expected_a, expected_t, *_ = scope['compute_distributional_gae_advantage_return'](
        rewards.T, quantiles.permute(1, 0, 2), torch.ones_like(rewards.T), .95, .95)
    torch.testing.assert_close(target.permute(1, 0, 2), expected_t, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(whiten(advantage, torch.ones_like(advantage)).T, expected_a,
                               atol=2e-6, rtol=2e-6)
    for clip in (None, .2):
        predicted = (quantiles + .3 * torch.randn_like(quantiles)).requires_grad_()
        reference = predicted.detach().clone().requires_grad_()
        actual = quantile_huber_loss(predicted, target, quantiles, value_clip=clip)
        expected = scope['compute_quantile_value_loss'](
            reference, quantiles, target, torch.ones(9, 3), float('inf') if clip is None else clip)[0]
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(predicted.grad, reference.grad)
    return {'targets_loss_gradients_and_value_clip_match_author': True,
            'reference_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    torch.set_num_threads(1)
    output = {'disppo': author_disppo_check()}
    probability = torch.tensor([.001, .01, .1, .25, .5, .9, .99], dtype=torch.float64)
    lower, upper = categorical_bounds(probability)
    for ratio in (lower, upper):
        q = probability * ratio
        kl = probability * (probability / q).log() + (1-probability) * ((1-probability)/(1-q)).log()
        torch.testing.assert_close(kl, torch.full_like(kl, KL_BUDGET), rtol=1e-7, atol=1e-9)
    assert (lower <= 1).all() and (upper >= 1).all()
    output['kl2clip'] = {'bernoulli_extrema_satisfy_categorical_budget': True,
                        'at_probability_025': [lower[3].item(), upper[3].item()]}

    scheduler = AdaptiveEntropy(DEFAULT_CONFIG)
    ema, accumulated, steps = None, 0., 0
    for scale in (1., 5., .1):
        td = torch.tensor([[scale, -scale*2], [scale/3, 0.]])
        scheduler.begin_batch(td)
        raw = torch.quantile(td.abs().flatten(), .9).item()
        for _ in range(6):
            ema = raw if ema is None else .95*ema + .05*raw
            accumulated += ema
            steps += 1
            expected = min(.008, max(.0004, DEFAULT_CONFIG['kappa'] * math.sqrt(accumulated/steps)))
            assert abs(scheduler.coefficient(torch.tensor(.5)) - expected) < 1e-14
    clone = AdaptiveEntropy(DEFAULT_CONFIG)
    clone.load_state_dict(scheduler.state_dict())
    assert clone.state_dict() == scheduler.state_dict()
    output['aes'] = {'independent_formula_and_restore_match': True, 'actor_steps': steps}

    # Same scalar error, same external value coefficient. Quantile loss has a
    # different normalization and saturates above kappa, so its gradient differs.
    center = torch.tensor(0., requires_grad=True)
    scalar_loss = .5 * (center + 100).square()
    scalar_grad = torch.autograd.grad(scalar_loss, center)[0]
    quantiles = center.expand(1, 1, 17)
    target = torch.full_like(quantiles, -100.)
    distributional_loss = .5 * quantile_huber_loss(quantiles, target, quantiles.detach())
    distributional_grad = torch.autograd.grad(distributional_loss, center)[0]
    output['value_gradient_scale_example'] = {'absolute_error': 100., 'external_vl_factor': .5,
        'scalar_mse_gradient': scalar_grad.item(), 'quantile_huber_center_gradient': distributional_grad.item(),
        'scope': 'Constructed scalar example. Not a measured production gradient or an Adam update ratio.'}
    from models.Unicorn import Unicorn
    from unittest.mock import patch
    torch.manual_seed(123)
    model = Unicorn([12, 8], 2, 55, 1e-4, 2e-4, ppo_variant='unicorn').eval()
    obs = torch.rand(6, 2, 12, 8)
    phase = torch.randint(0, 2, (6, 2, 5, 12)).float()
    attr = torch.rand(6, 2, 5, 55)
    mask = torch.zeros(6, 2, 5)
    with torch.no_grad(), patch('torch.randn_like', lambda x: torch.zeros_like(x)):
        batch = model(obs, phase, attr, mask, None)[0]
        hidden, policies = None, []
        for step in range(len(obs)):
            policy, hidden, *_ = model(obs[step], phase[step], attr[step], mask[step], hidden)
            policies.append(policy)
        replay_error = (batch - torch.cat(policies)).abs().max().item()
        assert replay_error < 2e-6
    with torch.no_grad():
        first = model(obs, phase, attr, mask, None)[0]
        second = model(obs, phase, attr, mask, None)[0]
    output['stochastic_policy_control'] = {
        'fixed_noise_step_vs_batch_max_error': replay_error,
        'eval_mode_fresh_noise_max_policy_difference': (first-second).abs().max().item(),
        'scope': 'Synthetic observations, unchanged weights. Zero-noise control checks GRU replay.'}
    from parameters import NETWORK_PARAMS
    runner = (ROOT / 'runner_unicorn.py').read_text()
    output['advantage_lambda_configuration'] = {
        'declared_LAMBDA_ADV': NETWORK_PARAMS.LAMBDA_ADV,
        'scalar_path_hardcodes_095': 'calculate_discount_return(deltas, gamma * 0.95)' in runner,
        'current_disppo_lambda': NETWORK_PARAMS.DISPPO['gae_lambda']}
    write(HERE / 'checks/code_audit.json', output)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
