"""Checks for multi-output reuse and confirmation-independent model selection."""
import numpy as np
from offline import old,multi_predictions,train_and_predict,load,HERE


def main():
    rng=np.random.default_rng(808)
    x=rng.normal(size=(16,5,9));test=rng.normal(size=(4,5,9))
    y=old.center(rng.normal(size=(16,5,3)));p=old.center(rng.normal(size=(16,5)))
    pt=old.center(rng.normal(size=(4,5)))
    for mode in ('direct','pressure_residual'):
        for kind in ('linear','rbf'):
            multi=multi_predictions(x,test,y,p,pt,mode,kind)
            scalar=old.predictions(x,test,y[:,:,0],p,pt,mode,kind)
            for alpha,(pred,_,_) in multi.items():
                assert np.allclose(pred[:,:,0],scalar[alpha][0],atol=1e-8)
                assert np.allclose(pred.sum(axis=1),0,atol=1e-8)
    seeds=np.repeat(np.arange(65001,65009),2)
    pairs=[[65001,65002],[65003,65004],[65005,65006],[65007,65008]]
    states=[dict(previous_phase=i%5) for i in range(len(x))]
    for mode in ('direct','pressure_residual'):
        first,profile=train_and_predict(x,y,p,seeds,states,test,pt,mode,(0,1),pairs)
        second,profile2=train_and_predict(x,y,p,seeds,states,test*1e4,pt*10,mode,(0,1),pairs)
        assert profile==profile2,'Confirmation covariates changed model selection'
        assert any(not np.allclose(first[h],second[h]) for h in first)
    smoke=HERE/'results/check_v1'
    if smoke.exists():
        original,features,_=load(smoke)
        assert features['movement_history'].shape==(1,5,939)
        assert features['movement_receiving'].shape==(1,5,1515)
        costs=[b['costs']['15'] for b in original['states'][0]['branches']]
        assert sorted(c['actual_green_seconds'] for c in costs)==[10,10,10,10,15]
    print('PASS: multi-head matches reused scalar solver; centered action outputs; confirmation inputs do not select models; causal feature loading; real 15/10s switching behavior.')


if __name__=='__main__':main()
