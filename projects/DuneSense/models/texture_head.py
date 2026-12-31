"""Train and validate regularized classifiers on frozen multi-scale CNN outputs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json,sys
import numpy as np
from config import ROOT,PROCESSED
OUT=ROOT/'outputs/advanced'
NAMES=['MobileNetV2','EfficientNetB0','ResNet50']
def dataset():
    source=PROCESSED/'indoor.npz'
    with np.load(source if source.exists() else OUT/'split.npz') as d:
        y,s=d['y'],d['split']
    return y,s
def normalized(x):
    return x/np.maximum(1e-7,np.linalg.norm(x,axis=1,keepdims=True))
def describe(blocks,mode):
    descriptors=[]
    for i,block in enumerate(blocks):
        if mode=='last' and i!=3: continue
        if mode=='texture' and i==3: continue
        for a in np.split(block.astype('float32'),2,axis=1):
            descriptors.append(normalized(np.sign(a)*np.sqrt(np.abs(a))))
    return normalized(np.concatenate(descriptors,axis=1))
def read(name):
    with np.load(OUT/(name+'.npz')) as d:
        return [d[k] for k in d.files]
def views(name,flip):
    blocks=read(name+'_normal')
    return [blocks,read(name+'_flip')] if flip else [blocks]
def stat(y,s):
    p=s>0
    m=np.zeros((2,2),int)
    np.add.at(m,(y,p.astype(int)),1)
    f1=2*m.diagonal()/(m.sum(0)+m.sum(1))
    pos=s[y==1,None]
    neg=s[y==0]
    return dict(correct=int(m.trace()),n=len(y),accuracy=float(m.trace()/len(y)),macro=float(f1.mean()),
                auc=float(((pos>neg)+.5*(pos==neg)).mean()),matrix=m.tolist())
def fit_head(x,y,alpha):
    center=x.mean(0)
    z=x-center
    a=z@z.T
    a.flat[::len(z)+1]+=alpha
    target=y.astype('float32')*2-1
    w=z.T@np.linalg.solve(a,target)
    return w,float(-center@w)
def search(name):
    labels,split=dataset()
    tr=split=='train'
    va=split=='validation'
    rows=[]
    raw=views(name,True)
    for mode in ['last','texture','all']:
        normal,mirror=[describe(b,mode) for b in raw]
        for flip in [False,True]:
            x=(normal+mirror)/2 if flip else normal
            for alpha in [.01,.1,1.]:
                w,b=fit_head(x[tr],labels[tr],alpha)
                scores=x[va]@w+b
                mse=float(np.mean((scores-(2*labels[va]-1))**2))
                r=dict(name=name,mode=mode,flip=flip,alpha=alpha,mse=mse,**stat(labels[va],scores))
                rows.append(r)
    (OUT/(name+'_validation.json')).write_text(json.dumps(rows,indent=2))
    print('Best validation',max(rows,key=rank))
def rank(r):
    return r['macro'],not r['flip'],-r['mse']
def refit(spec):
    x=np.mean([describe(b,spec['mode']) for b in views(spec['name'],spec['flip'])],axis=0)
    y,split=dataset()
    train=split=='train'
    w,b=fit_head(x[train],y[train],spec['alpha'])
    return x@w+b,w,b
def select():
    choices={}
    for name in NAMES:
        rows=json.loads((OUT/(name+'_validation.json')).read_text())
        choices[name]=max(rows,key=rank)
    # Ties across backbones prefer the smaller parameter count (NAMES order).
    winner=max(choices,key=lambda k:choices[k]['macro'])
    return choices,winner
if __name__=='__main__':
    for name in sys.argv[1:] or NAMES:search(name)
