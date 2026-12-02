"""Check causal history and held-out-label isolation before fitting real data."""
import numpy as np
from offline import past_statistics, center, kernel_pair, fit_nested


def main():
    rng=np.random.default_rng(1729)
    seconds=rng.normal(size=(180,56))
    a=past_statistics(seconds,120,7)
    changed=seconds.copy();changed[120:]=rng.normal(1e6,1e3,size=changed[120:].shape)
    assert np.array_equal(a,past_statistics(changed,120,7)), 'Future history leaked'
    changed[119,13]+=100
    assert not np.array_equal(a,past_statistics(changed,120,7)), 'Past history ignored'
    x=rng.normal(size=(12,5,7));y=center(rng.normal(size=(12,5)))
    p=center(rng.normal(size=(12,5)));seeds=np.repeat([11,22,33,44],3)
    states=[dict(previous_phase=i%5) for i in range(12)]
    for kind in ('linear','rbf'):
        e,v,k=kernel_pair(x[:9],x[9:],kind)
        e2,v2,_=kernel_pair(x[:9],x[9:]*1e6,kind)
        assert np.array_equal(e,e2) and np.array_equal(v,v2), 'Test covariates changed training transform'
        assert np.allclose(k.reshape(3,5,45).sum(1),0,atol=1e-8)
    for mode in ('direct','pressure_residual'):
        first,folds=fit_nested(x,y,p,seeds,states,mode)
        corrupt=y.copy();corrupt[seeds==11]=center(rng.normal(1e5,1e4,size=(3,5)))
        second,folds2=fit_nested(x,corrupt,p,seeds,states,mode)
        assert np.array_equal(first[seeds==11],second[seeds==11]), 'Held-out labels changed their predictions'
        assert folds[0]==folds2[0], 'Held-out labels changed model selection'
    print('PASS: future-history exclusion; train-only scaling/kernels; zero-sum action contrasts; held-out labels cannot affect predictions or inner selection.')


if __name__=='__main__':main()
