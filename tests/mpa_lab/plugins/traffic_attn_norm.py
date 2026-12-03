from lab_method import MpaMethod

class Method(MpaMethod):
    name='traffic_attn_norm'
    SPEC=dict(name=name,mechanism='Same traffic_attn parameters, with smooth relative RMS residual bound instead of elementwise tanh')
