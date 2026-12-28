"""Environment adapter copied into the study's frozen env package."""
from .native_matsc import MATSC_Env as NativeEnvironment


class MATSC_Env(NativeEnvironment):
    def __init__(self, server_number, run, test=False, network=None, schema=None):
        if not test:
            schema = dict(input_dim=[36, 8], int_vec_dim=55, max_phases=12)
        super().__init__(server_number, run, test=test, network=network, schema=schema)
