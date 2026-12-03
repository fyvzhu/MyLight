from lab_method import MpaMethod

class Method(MpaMethod):
    name='phase_pool'
    SPEC=dict(name=name,mechanism='Fixed G/g/r pooling and matched Q/K/V/MLP residual')
