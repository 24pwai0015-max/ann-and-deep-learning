"""Compare equal-source weighting with the locked indoor-only classifier."""
from phase2d import out, encode, stats, np, json
def regions(split):
    with np.load(out/f"regions-{split}.npz") as data:
        ids=data["ids"]
        valid=np.isin(ids,[101,117,118])
        x=data["x"][valid]
        y=np.array([[101,117,118].index(i) for i in ids[valid]])
        assert len(np.unique(y))==3
        return x,y

def embed(x):
    return np.vstack([encode(x[i:i+12]) for i in range(0,len(x),12)])

if __name__=="__main__":
    raw,yt=regions("train")
    xt=embed(raw)
    with np.load(out/"features.npz") as f:
        x,y,s=f["x"],f["y"],f["split"]
    tr=s=="train"
    # Equal total weight for the two training sources, fixed regularization.
    X=np.vstack([x[tr],xt])
    Y=np.eye(3)[np.r_[y[tr],yt]]
    mass=np.r_[np.ones(tr.sum()),np.full(len(yt),tr.sum()/len(yt))]
    mu=np.average(X,axis=0,weights=mass)
    prior=np.average(Y,axis=0,weights=mass)
    z=(X-mu)*np.sqrt(mass[:,None])
    gram=z@z.T
    gram.flat[::len(z)+1]+=.1
    w=z.T@np.linalg.solve(gram,(Y-prior)*np.sqrt(mass[:,None]))
    b=prior-mu@w
    np.savez(out/"mixed.npz",w=w.astype("float32"),b=b.astype("float32"),labels=["carpet","tiles","wood"])
    test,truth=regions("test")
    hashes={a.tobytes() for a in raw}
    assert all(a.tobytes() not in hashes for a in test)
    a=embed(test)
    with np.load(out/"mixed.npz") as head:
        w,b=head["w"],head["b"]
    res=dict(train_regions=np.bincount(yt).tolist(),archive=stats(x[s=="test"]@w+b,y[s=="test"]),
             external=stats(a@w+b,truth))
    print(res)
    (out/"mixed.json").write_text(json.dumps(res,indent=2))
