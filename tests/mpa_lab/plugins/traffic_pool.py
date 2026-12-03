from lab_method import MpaMethod

class Method(MpaMethod):
    name='traffic_pool'
    SPEC=dict(name=name,mechanism='Service/waiting/receiving-restricted fixed pooling and explicit traffic descriptors')
