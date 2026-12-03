from lab_method import MpaMethod

class Method(MpaMethod):
    name='readout_attn'
    SPEC=dict(name=name,mechanism='Original movement QK readout; remove only direct +Q skip; tanh output')
