"""Bounded demand contexts. Training only; never mutates a validation route."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

CONTEXTS = (
    dict(name='nominal',scale=1.,imbalance=1.,burst=1.),
    dict(name='light',scale=.85,imbalance=1.,burst=1.),
    dict(name='moderate_peak',scale=1.1,imbalance=1.,burst=1.),
    dict(name='directional',scale=1.,imbalance=1.25,burst=1.),
    dict(name='short_burst',scale=1.,imbalance=1.,burst=1.3),
)


class Curriculum:
    def __init__(self,cfg):
        self.nominal=float(cfg.get('nominal_fraction',.6));self.seed=int(cfg.get('seed',0))
        if not .5<=self.nominal<=.95:raise ValueError('Retain at least half nominal demand')
        self.counts=np.zeros(len(CONTEXTS),dtype=np.int64)
        self.means=np.zeros(len(CONTEXTS));self.progress=np.zeros(len(CONTEXTS))

    def probabilities(self, uniform=False):
        p=np.zeros(len(CONTEXTS));p[0]=self.nominal
        score=np.ones(len(CONTEXTS)-1) if uniform else (
            1./np.sqrt(1+self.counts[1:])+np.clip(np.abs(self.progress[1:]),0,1))
        p[1:]=(1-self.nominal)*score/score.sum();return p

    def choose(self,worker,update,validation=False,uniform=False):
        if validation:return 0
        # Counter-based private randomness is independent of policy/SUMO RNGs.
        stamp=f'{self.seed}:{worker}:{update}'.encode()
        unit=int.from_bytes(hashlib.sha256(stamp).digest()[:8],'big')/2**64
        return min(int(np.searchsorted(self.probabilities(uniform).cumsum(),unit,side='right')),len(CONTEXTS)-1)

    def observe(self,context,score):
        if not 0<=context<len(CONTEXTS) or not np.isfinite(score):raise ValueError('Invalid training context feedback')
        old=self.means[context];count=self.counts[context]
        self.counts[context]+=1
        self.means[context]=score if count==0 else .9*old+.1*score
        if count:self.progress[context]=.9*self.progress[context]+.1*(score-old)

    def state_dict(self):
        return {k:getattr(self,k).tolist() for k in ('counts','means','progress')}

    def load_state_dict(self,state):
        for k in ('counts','means','progress'):
            value=np.asarray(state[k],dtype=np.int64 if k=='counts' else np.float64)
            if value.shape!=(len(CONTEXTS),) or not np.isfinite(value).all():raise ValueError('Curriculum state shape/value mismatch')
            setattr(self,k,value.copy())


def transform_routes(path,context):
    path=Path(path);tree=ET.parse(path);flows=tree.findall('flow')
    if not flows or any('vehsPerHour' not in f.attrib for f in flows):
        raise ValueError('Registered contexts require explicit vehsPerHour flows')
    direction={}
    networks=list(path.parent.glob('*.net.xml'))
    if networks:
        net=ET.parse(networks[0]).getroot()
        nodes={n.attrib['id']:(float(n.attrib['x']),float(n.attrib['y'])) for n in net.findall('junction') if 'x' in n.attrib}
        center=np.mean(list(nodes.values()),axis=0)
        for edge in net.findall('edge'):
            xy=nodes.get(edge.attrib.get('from'))
            if xy:direction[edge.attrib['id']]=abs(xy[0]-center[0])>=abs(xy[1]-center[1])
    rates=[];weights=[];factors=[]
    for flow in flows:
        a=flow.attrib;rate=float(a['vehsPerHour']);duration=float(a['end'])-float(a['begin'])
        if rate<0 or duration<=0:raise ValueError('Invalid flow volume/time')
        horizontal=direction.get(a['from'],True)
        im=float(context.get('imbalance',1.));factor=im if horizontal else 1./im
        if 900<=float(a['begin'])<1200:factor*=float(context.get('burst',1.))
        rates.append(rate);weights.append(duration);factors.append(factor)
    rates=np.asarray(rates);weights=np.asarray(weights);factors=np.asarray(factors)
    original=float((rates*weights).sum())
    scale=float(context.get('scale',1.))
    normalization=scale*original/max(float((rates*weights*factors).sum()),1e-12)
    for f,rate,factor in zip(flows,rates,factors):f.set('vehsPerHour',format(rate*factor*normalization,'.9g'))
    tree.write(path,encoding='unicode')
    return dict(context=context,original_demand_seconds=original,
                new_demand_seconds=float((rates*weights*factors*normalization).sum()))
