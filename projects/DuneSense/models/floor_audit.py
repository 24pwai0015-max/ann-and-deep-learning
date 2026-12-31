"""A diagnostic grouped split to expose correlated floor appearances."""
import json
import numpy as np
from models.texture_head import OUT,dataset,read,describe,fit_head,stat

def audit():
    y,s=dataset()
    x=describe(read('MobileNetV2_normal'),'all')
    v=x[s=='test']@x[s=='train'].T
    # Unsupervised spherical k-means. Construct clusters before reading labels.
    rng=np.random.default_rng(73)
    centers=x[rng.choice(len(x),40,replace=False)]
    for _ in range(25):
        g=(x@centers.T).argmax(1)
        for k in range(len(centers)):
            if (g==k).any():
                a=x[g==k].mean(0)
                centers[k]=a/np.linalg.norm(a)
    # Balance fold sizes greedily. Never split a cluster.
    size=np.zeros(5,int)
    fold=np.zeros(len(y),int)
    for k in np.argsort(-np.bincount(g)):
        f=size.argmin()
        fold[g==k]=f
        size[f]+=sum(g==k)
    margins=np.zeros(len(y))
    for f in range(5):
        train=fold!=f
        assert not set(g[train]).intersection(g[~train])
        w,b=fit_head(x[train],y[train],.1)
        margins[~train]=x[~train]@w+b
    info=dict(grouped=stat(y,margins),fold_sizes=size.tolist(),max_similarity=float(v.max()),
              median_similarity=float(np.median(v.max(1))),above_99=int((v.max(1)>.99).sum()))
    print(info)
    (OUT/'audit.json').write_text(json.dumps(info,indent=2))
    return info

if __name__=='__main__':audit()
