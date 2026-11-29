"""Test-only hybrid adaptation. Production files are never modified in place."""
import ast
import inspect
import textwrap

VERSION = 'scalar_mse_empirical_return_quantile_aux_v1'


def install_progress(remote_runner):
    modified = remote_runner.__ray_metadata__.modified_class
    base = modified.__ray_actor_class__
    if getattr(base, '_progress_installed', False):
        return
    original = base.run_episode_single_threaded
    def episode(self):
        print(f'[Sampler] worker={self.id} round={self.curr_episode} started', flush=True)
        result = original(self)
        print(f'[Sampler] worker={self.id} round={self.curr_episode} finished states={self.episode_step}', flush=True)
        return result
    base.run_episode_single_threaded = episode
    modified.run_episode_single_threaded = episode
    base._progress_installed = True


def is_hybrid(experiment):
    return experiment['method'] in ('hybrid_low', 'hybrid_high', 'hybrid_zero')


def install_runner(remote_runner, experiment):
    """Keep original scalar returns/GAE and append the sampled old quantiles."""
    if not is_hybrid(experiment):
        return
    modified = remote_runner.__ray_metadata__.modified_class
    base = modified.__ray_actor_class__
    if getattr(base, '_hybrid_installed', False):
        return
    original = base.calculate_advantage_values

    def calculate(self):
        network = self.local_network
        if network.ppo_variant == 'unicorn':
            return original(self)
        original_forward = network.forward_v
        variant = network.ppo_variant
        captured, quantiles = [], []
        hook = network.critic_network.value_layer[2].register_forward_hook(
            lambda module, inputs, output: captured.append(output))

        def scalar_forward(*args, **kwargs):
            result = original_forward(*args, **kwargs)
            mask = args[3] if len(args) > 3 else kwargs['mask']
            scalar = captured[-1].reshape(*mask.shape).masked_fill(mask.bool(), 0).sum(-1, keepdim=True)
            quantiles.append(result[0])
            return (scalar, *result[1:])

        try:
            network.ppo_variant = 'unicorn'
            network.forward_v = scalar_forward
            result = original(self)
        finally:
            network.ppo_variant = variant
            del network.forward_v  # restore class dispatch, without a bound-method pickle
            hook.remove()
        if len(quantiles) != 1 or len(self.return_buffers) != 10:
            raise RuntimeError('Review hybrid sampling adaptation against the current Runner')
        self.return_buffers.append(quantiles[0][:-1].detach())
        return result

    base.calculate_advantage_values = calculate
    modified.calculate_advantage_values = calculate
    base._hybrid_installed = True


def hybrid_update(original, experiment, log=None):
    """Use the unchanged PPO function, replacing only its Critic value-loss node."""
    if not is_hybrid(experiment):
        return original
    import torch
    from disppo import quantile_huber_loss
    from parameters import NETWORK_PARAMS as P
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    replacements = []

    class Replace(ast.NodeTransformer):
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == 'distributional':
                names = [x.targets[0].id for x in node.orelse
                         if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)]
                if names != ['value_loss', 'value_loss']:
                    raise RuntimeError('Review production value-loss AST before using hybrid')
                replacements.append(node)
                return ast.parse('value_loss = _hybrid_value_loss(values, batch_target_values, batch_phase_mask)').body[0]
            return self.generic_visit(node)

    tree = Replace().visit(tree)
    if len(replacements) != 1:
        raise RuntimeError('Expected exactly one native Critic value-loss branch')
    scope = dict(original.__globals__)
    function_name = tree.body[0].name
    exec(compile(ast.fix_missing_locations(tree), '<test-only hybrid PPO>', 'exec'), scope)
    native = scope[function_name]

    def update(network, device, experience_buffers, **kwargs):
        captured, diagnostics = [], []
        hook = network.critic_network.value_layer[2].register_forward_hook(
            lambda module, inputs, output: captured.append(output))

        def value_loss(q, target, mask):
            scalar = captured[-1].reshape(*mask.shape).masked_fill(mask.bool(), 0).sum(-1)
            mse = (scalar - target).square().mean()
            eta = experiment['eta']
            qr = quantile_huber_loss(q, target.unsqueeze(-1).expand_as(q), q.detach(),
                                      kappa=network.disppo_config['huber_kappa']) if eta else mse.new_zeros(())
            diagnostics.append({'mse': float(mse.detach()), 'quantile': float(qr.detach()),
                                'eta': eta, 'weighted_quantile': eta * float(qr.detach())})
            # Native code multiplies this entire value_loss by VL_FACTOR.
            return mse + eta / P.VL_FACTOR * qr

        scope['_hybrid_value_loss'] = value_loss
        try:
            result = native(network, device, experience_buffers, **kwargs)
            if not all(torch.isfinite(torch.as_tensor(x)) for x in result):
                raise FloatingPointError('Nonfinite hybrid PPO metrics')
        finally:
            hook.remove()
            scope.pop('_hybrid_value_loss', None)
        if log is not None:
            log({key: sum(d[key] for d in diagnostics) / len(diagnostics) for key in diagnostics[0]})
        return result

    return update
