"""Separate CPU latent draws from Categorical draws without changing model code."""
from contextlib import contextmanager


class LatentStream:
    def __init__(self, seed):
        import torch
        self.state = torch.Generator(device='cpu').manual_seed(seed).get_state()

    @contextmanager
    def enter(self):
        import torch
        # Protect the caller's action stream, including exceptional exits.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.state)
            try:
                yield
            finally:
                self.state = torch.get_rng_state()

    @contextmanager
    def wrap(self, module):
        original = module.forward

        def forward(*args, **kwargs):
            with self.enter():
                return original(*args, **kwargs)

        module.forward = forward
        try:
            yield
        finally:
            # Restore class dispatch; do not leave a bound method in the object.
            del module.forward
