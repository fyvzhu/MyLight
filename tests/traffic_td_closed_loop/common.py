"""Causal feature adapter and exportable version of the checked ridge solver."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
MECHANISM=ROOT/'tests/traffic_td_mechanism'
spec=importlib.util.spec_from_file_location('mechanism_probe',MECHANISM/'offline.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
old=probe.old
STUDY=MECHANISM/'results/mechanism_v1'
FITTED=MECHANISM/'results/offline_v1'
SOURCE=ROOT/'tests/isr_traffic_diagnostics/results/pilot_grid5x5_v1'
METHODS={'geometry':('phase_geometry',0),'queue':('raw',1),'receiving':('movement_receiving',0)}


def features(observation,phase,attributes,previous,current,past,yellow=5.,period=15.,group='raw'):
    n=len(observation);result=[]
    for i in range(n):
        raw=observation[i].astype(float).ravel();aux=[];representation=[]
        for a in range(5):
            aux.append(np.r_[phase[i,a],attributes[i,a],np.eye(5)[a],float(a==previous[i])])
            representation.append(np.r_[raw,np.outer(np.eye(5)[a],raw).ravel()])
        aux=np.asarray(aux)
        if group=='phase_geometry':result.append(aux);continue
        base=np.c_[aux,np.asarray(representation)]
        if group=='raw':result.append(base);continue
        c=current[i].astype(float);p=past[:,i].astype(float)
        h=np.c_[c[:,:3],(c[None,:,:3]-p[:,:,:3]).transpose(1,0,2).reshape(12,-1)]
        receive=np.c_[c[:,3:],(c[None,:,3:]-p[:,:,3:]).transpose(1,0,2).reshape(12,-1)]
        receive=np.c_[receive,c[:,0]*c[:,3],c[:,2]*c[:,3],c[:,0]*c[:,5],np.minimum(c[:,0]+c[:,2],c[:,4])]
        histories=[];receiving=[]
        for a in range(5):
            switch=float(a!=previous[i])
            histories.append(np.r_[h.ravel(),(h*phase[i,a,:,None]).ravel(),period-yellow*switch,yellow*switch])
            receiving.append(np.r_[receive.ravel(),(receive*phase[i,a,:,None]).ravel()])
        result.append(np.c_[base,np.asarray(histories),np.asarray(receiving)])
    return np.asarray(result)


def pressure_scores(phase,current):
    return np.sum(phase*(current[:,None,:,0]-current[:,None,:,1]),axis=-1)


def block_rows(k):return k-np.repeat(k.reshape(-1,5,k.shape[1]).mean(1),5,axis=0)


class FrozenHead:
    def __init__(self,arrays):self.a=arrays

    @classmethod
    def fit(cls,x,y,p,kind,alpha):
        n,a,d=x.shape;flat=x.reshape(-1,d);mean=flat.mean(0);scale=flat.std(0);keep=scale>1e-7
        train=(flat[:,keep]-mean[keep])/scale[keep];divisor=max(train.shape[1],1)
        if kind=='linear':kernel=train@train.T/divisor;bandwidth=1.
        else:
            distance=np.maximum(0,(train*train).sum(1)[:,None]+(train*train).sum(1)[None,:]-2*train@train.T)/divisor
            bandwidth=float(np.median(distance[distance>1e-10])) if np.any(distance>1e-10) else 1.
            kernel=np.exp(-distance/(2*bandwidth))
        kernel=block_rows(block_rows(kernel).T).T
        norm=max(float(np.trace(kernel)/len(kernel)),1e-12);kernel/=norm
        eigen,vectors=np.linalg.eigh((kernel+kernel.T)/2);eigen=np.maximum(eigen,0)
        beta=(p[...,None]*y).sum(axis=(0,1))/max(float((p*p).sum()),1e-30);beta[:2]=np.maximum(beta[:2],0)
        residual=y-p[...,None]*beta
        coef=vectors@((vectors.T@residual.reshape(-1,3))/(eigen[:,None]+alpha*p.size))
        return cls(dict(mean=mean,scale=scale,keep=keep,train=train,beta=beta,coef=coef,
                        norm=np.asarray(norm),bandwidth=np.asarray(bandwidth),kind=np.asarray(kind)))

    def predict(self,x,p):
        a=self.a;flat=x.reshape(-1,x.shape[-1]);test=(flat[:,a['keep']]-a['mean'][a['keep']])/a['scale'][a['keep']]
        train=a['train'];divisor=max(train.shape[1],1)
        if str(a['kind'])=='linear':cross=test@train.T/divisor
        else:
            distance=np.maximum(0,(test*test).sum(1)[:,None]+(train*train).sum(1)[None,:]-2*test@train.T)/divisor
            cross=np.exp(-distance/(2*float(a['bandwidth'])))
        cross=block_rows(block_rows(cross.T).T)/a['norm']
        return p[...,None]*a['beta']+(cross@a['coef']).reshape(*p.shape,3)

    def save(self,path):np.savez_compressed(path,**self.a)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:return cls({k:z[k] for k in z.files})


def mix(policy,recommended,strength):
    if strength==0:return policy
    one=np.eye(5,dtype=policy.dtype)[recommended]
    return (1-strength)*policy+strength*one


def training_data():
    data,x,hashes=probe.load(STUDY);states=data['states']
    rules=json.loads((MECHANISM/'screening.json').read_text())
    idx=np.asarray([i for i,s in enumerate(states) if s['seed'] in rules['training_seeds']])
    s=[states[i] for i in idx]
    y=old.center(np.asarray([[[b['costs']['15']['regional_queue_vehicle_seconds']/15,
                               b['costs']['15']['focal_queue_end'],b['costs']['15']['focal_discharge']]
                              for b in state['branches']] for state in s]))
    p=old.center(-np.asarray([state['pressure_scores'] for state in s],dtype=float))
    return s,{k:v[idx] for k,v in x.items()},y,p,hashes,rules
