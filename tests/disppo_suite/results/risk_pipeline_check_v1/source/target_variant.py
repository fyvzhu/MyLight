"""Test-only scalar TD(lambda) target. The original Actor GAE stays unchanged."""
VERSION = 'scalar_td_lambda_mse_control_v1'


def verify_pairing_record(case, filename, key):
    """Fail before optimization if archived A/C and new B are not paired."""
    import json
    from pathlib import Path
    case = Path(case)
    expected = json.loads((case/'pairing_reference.json').read_text())[filename][key]
    actual = json.loads((case/filename).read_text())[key]
    if actual != expected:
        raise RuntimeError(f'Initial A/B/C pairing mismatch: {filename}; no PPO update allowed')
    seen = getattr(verify_pairing_record, '_seen', set())
    marker = (str(case), filename)
    if marker not in seen:
        print(f'[Pairing] {filename}: matches archived A/C', flush=True)
        seen.add(marker)
        verify_pairing_record._seen = seen


def scalar_td_targets(rewards, values, gamma, lam):
    """values includes the explicit next-state bootstrap, shape [T+1,N,1]."""
    from disppo import distributional_gae
    if values.shape[-1] != 1 or len(values) != len(rewards)+1:
        raise ValueError('Expected scalar values with one extra bootstrap state')
    _, targets = distributional_gae(rewards, values[:-1], values[-1], gamma, lam)
    return targets.squeeze(-1)


def install_runner(remote_runner, experiment):
    if experiment['method'] != 'scalar_td_lambda':
        return
    import torch
    from parameters import NETWORK_PARAMS
    modified = remote_runner.__ray_metadata__.modified_class
    base = modified.__ray_actor_class__
    if getattr(base, '_scalar_td_lambda_installed', False):
        return
    original = base.calculate_advantage_values

    def calculate(self):
        if self.local_network.ppo_variant != 'unicorn':
            raise ValueError('Scalar TD(lambda) requires the unchanged scalar architecture')
        captured = []
        hook = self.local_network.critic_network.register_forward_hook(
            lambda module, inputs, output: captured.append(output[0]))
        try:
            result = original(self)
        finally:
            hook.remove()
        if len(captured) != 1 or len(self.return_buffers) != 10:
            raise RuntimeError('Review target-only adaptation against the frozen Runner')
        rewards = torch.as_tensor(self.experience_buffers[2], dtype=captured[0].dtype,
                                  device=captured[0].device)[:-1]
        self.return_buffers[9] = scalar_td_targets(rewards, captured[0], NETWORK_PARAMS.GAMMA,
                                                   experiment['critic_lambda'])
        return result

    base._scalar_td_lambda_original = original
    base.calculate_advantage_values = calculate
    modified.calculate_advantage_values = calculate
    base._scalar_td_lambda_installed = True
