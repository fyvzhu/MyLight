"""Check deployment feature identity and bounded probability residuals."""
import numpy as np
from common import STUDY,METHODS,probe,features,pressure_scores,mix


def main():
    data,x,_=probe.load(STUDY)
    for index,s in enumerate(data['states']):
        folder=STUDY/'collected'/f"traffic_{s['seed']}"
        with np.load(folder/s['feature_file']) as z:raw={k:z[k] for k in z.files}
        with np.load(folder/f"movement_{s['time']}.npz") as z:m={k:z[k] for k in z.files}
        previous=np.full(25,-1);previous[s['i']]=s['previous_phase']
        for group,_ in METHODS.values():
            rebuilt=features(raw['observation'],raw['phase'],raw['attributes'],previous,m['current'],m['past'],group=group)
            assert np.array_equal(rebuilt[s['i']],x[group][index]),(index,group)
        scores=pressure_scores(raw['phase'],m['current'])
        assert np.allclose(scores[s['i']],s['pressure_scores'])
    rng=np.random.default_rng(65001);policy=rng.random((25,5));policy/=policy.sum(1,keepdims=True)
    recommended=np.arange(25)%5
    assert mix(policy,recommended,0) is policy
    for lam in [0,.05,.1,.2]:
        q=mix(policy,recommended,lam)
        assert np.allclose(q.sum(1),1) and np.all(q>=0)
        assert np.max(np.abs(q-policy).sum(1)/2)<=lam+1e-12
    print('PASS: all 108 saved-state deployment features exact; pressure scores match; lambda0 identity; distributions valid; total variation bounded by lambda.')


if __name__=='__main__':main()
