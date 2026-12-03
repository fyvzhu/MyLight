from lab_method import MpaMethod

class Method(MpaMethod):
    name='traffic_attn'
    SPEC=dict(name=name,mechanism='Same groups/descriptors as traffic_pool; learned within-group QK readout; tanh output')
