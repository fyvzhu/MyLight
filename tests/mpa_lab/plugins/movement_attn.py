from lab_method import MpaMethod

class Method(MpaMethod):
    name='movement_attn'
    SPEC=dict(name=name,mechanism='Phase queries read separate movement tokens; no learned relation bias')
