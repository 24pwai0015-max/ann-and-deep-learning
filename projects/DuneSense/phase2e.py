"""Phase 2E: fixed source splits and calibration for the mobile three-class CNN."""
from pathlib import Path
import hashlib, json
from phase2d import out as old, labels, encode, stats, np

dest=old.parent/"phase2e"
dest.mkdir(exist_ok=True)
def source(name):
    path=old/f"regions-{name}.npz"
    with np.load(path) as data:
        ids=data["ids"]
        keep=np.isin(ids,[101,117,118])
        raw=data["x"][keep]
        scenes=data['scenes'][keep] if 'scenes' in data else None
        y=np.searchsorted([101,117,118],ids[keep])
    keys={hashlib.sha256(i.tobytes()).digest() for i in raw}
    assert len(keys)==len(y)
    x=np.vstack([encode(raw[i:i+16]) for i in range(0,len(y),16)])
    return x,y,keys,scenes

def fit(x,y,weights,a):
    center=np.average(x,axis=0,weights=weights)
    target=np.eye(3)[y]
    prior=np.average(target,axis=0,weights=weights)
    scale=np.sqrt(weights[:,None])
    z=scale*(x-center)
    gram=z@z.T
    gram.flat[::len(z)+1]+=a
    w=z.T@np.linalg.solve(gram,scale*(target-prior))
    return w.astype("float32"),(prior-center@w).astype("float32")

def prob(scores,k):
    p=np.exp((scores-scores.max(1,keepdims=True))*k)
    return p/p.sum(1,keepdims=True)

def measure(scores,y,k):
    p=prob(scores,k)
    conf=p.max(1)
    correct=p.argmax(1)==y
    use=conf>=.85
    bins=np.minimum((conf*10).astype(int),9)
    return dict(**stats(scores,y),brier=float(np.mean(((p-np.eye(3)[y])**2).sum(1))),
        ece=float(sum(abs((conf-correct)[bins==i].sum()) for i in range(10))/len(y)),
        accepted=int(use.sum()),accepted_correct=int(correct[use].sum()))

def main():
    with np.load(old/"features.npz") as f:
        tr=f["split"]=="train"
        x,y=f["x"][tr],f["y"][tr]
        test=f["split"]=="test"
        archive=f["x"][test],f["y"][test]
    a,b,c=(source(n) for n in ("train","fit","cal"))
    assert not a[2]&b[2] and not (a[2]|b[2])&c[2]
    xt=np.vstack([a[0],b[0]])
    yt=np.r_[a[1],b[1]]
    # Never use the previously inspected external test to fit or select.
    tune=np.array([int(h[:2],16)<128 for h in c[3]])
    xv,yv=c[0][tune],c[1][tune]
    xc,yc=c[0][~tune],c[1][~tune]
    assert not set(a[3])&set(b[3])
    assert not (set(a[3])|set(b[3]))&set(c[3])
    assert all(len(np.unique(y0))==3 for y0 in [yv,yc])
    records=[]
    for late in (.35,1.,2.):
      # Scale the final 1,280 channels (means and deviations), then fold into W.
      factors=np.ones(x.shape[1],dtype="float32")
      factors[-2560:]=late
      for mass in (.1,1.,4.):
        for alpha in (.03,.3,3.):
            w,d=fit(np.vstack([x,xt])*factors,np.r_[y,yt],np.r_[np.full(len(x),mass*len(xt)/len(x)),np.ones(len(xt))],alpha)
            w*=factors[:,None]
            s=xv@w+d
            loss=float(np.mean((s-np.eye(3)[yv])**2))
            records.append((loss,mass,alpha,late,w,d))
    loss,mass,alpha,late,w,d=min(records,key=lambda item:item[0])
    z=xc@w+d
    k=float(min(np.geomspace(.25,32,101),key=lambda k:-np.log(prob(z,k)[np.arange(len(yc)),yc]).mean()))
    target=dest/"calibrated.npz"
    np.savez(target,w=w,b=d,labels=labels,scale=k)
    print("Locked",mass,alpha,k,flush=True)
    xtest,ytest,keys,blind_scenes=source("blind")
    with np.load(old/"regions-test.npz") as prior_test:
        assert not set(blind_scenes)&(set(a[3])|set(b[3])|set(c[3])|set(prior_test["scenes"]))
    assert not keys&(a[2]|b[2]|c[2]|source_keys("test"))
    with np.load(old/"mixed.npz") as previous:
        before=stats(xtest@previous["w"]+previous["b"],ytest)
    scores=xtest@w+d
    result=dict(blind_scenes=len(set(blind_scenes)),train=[len(x),len(yt)],selection=len(yv),calibration=len(yc),mass=mass,late=late,alpha=alpha,scale=k,
        archive=measure(archive[0]@w+d,archive[1],k),previous=before,raw=measure(scores,ytest,1),
        calibrated=measure(scores,ytest,k),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    print(result)
    Path("phase2d-results/phase2e.json").write_text(json.dumps(result,indent=2))

def source_keys(name):
    with np.load(old/f"regions-{name}.npz") as f:
        return {hashlib.sha256(i.tobytes()).digest() for i in f["x"]}

if __name__=="__main__":
    main()
