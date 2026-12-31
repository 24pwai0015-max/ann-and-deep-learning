# %% md
# DuneSense | Indoor surfaces and charge forecasting
ANN and Deep Learning, Semester 5. Project team and contributions are listed in the accompanying course report.

Run from the extracted project root using Python 3.12. This study trains two candidates in memory, benchmarks the bundled Keras models and exports the winning validation configurations separately. Training uses real observations. See the report for attribution and limitations.
# %%
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from models.indoor import views, scores, keras, tf
from models.architecture_mlp import build, risk, bat
from models.optimize_battery import samples, battery_table, H
from models.indoor_data import LABELS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path("outputs/final")
out.mkdir(parents=True,exist_ok=True)
arch=Path("outputs/optimization/architectures")
tf.config.experimental.enable_op_determinism()
keras.utils.set_random_seed(42)
rng=np.random.default_rng(42)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":12})
teal,navy,gold="#008577","#17324b","#c26423"
def plot(name):
    plt.tight_layout()
    file=out/(name+".png")
    plt.savefig(file,dpi=155,bbox_inches="tight")
    plt.close()
    try:
        from IPython.display import Image, display
        display(Image(filename=str(file),width=820))
    except ImportError:
        print("Figure",file)
def save(name,obj):
    (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False))
def load(path):
    return keras.models.load_model(path,compile=False)
print("TensorFlow",tf.__version__,"Keras",keras.__version__)
# %% md
## 1. Inspect the data
The authors' [indoor photographs](https://zenodo.org/records/8415260) were resized to 96 pixels after checking file hashes. The supplied cache excludes wood, 76 duplicates and one near-copy. The raw preprocessing code is in models/indoor_data.py. The two [RoboBATT](https://zenodo.org/records/21853137) records stay separate. Time ordering and CRC checks are in analytics/health_audit.py.
# %%
with np.load("data/processed/indoor.npz") as d:
    images,labels,parts,names=[d[k] for k in ("x","y","split","names")]
def group(s):
    return images[parts==s],labels[parts==s]
tx,ty=group("train")
vx,vy=group("validation")
qx,qy=group("test")
assert len(set(map(bytes,images)))==len(images)
print(images.shape,images.dtype)
print(pd.crosstab(parts,np.array(LABELS)[labels]))
A,B=[battery_table(k)[1] for k in "ab"]
for k,d in zip("AB",[A,B]):
    print(k,len(d),"rows at 10 Hz")
    print(d[["mean_soc_pct","total_output_current_A"]].describe().round(3))
    assert not d[["mean_soc_pct","total_output_current_A"]].isna().any().any()
fig,ax=plt.subplots(1,3,figsize=(10,3))
for j in range(2):
    for i,(s,c) in enumerate(zip(["train","validation","test"],[navy,teal,gold])):
        ax[0].bar(j+(i-1)*.23,sum(group(s)[1]==j),.22,color=c,label=s if j==0 else None)
ax[0].set(xticks=[0,1],xticklabels=LABELS,title="Photos by split",ylabel="Photographs")
ax[0].legend(frameon=False,fontsize=8)
for d,k,c in [(A,"A",navy),(B,"B",gold)]:
    ax[1].plot(np.arange(len(d))[::300]/36000,d.mean_soc_pct.iloc[::300],color=c,label=k)
    ax[2].hist(d.total_output_current_A,bins=36,color=c,alpha=.65,label=k,density=True)
ax[1].set(title="Mean pack charge",xlabel="Hours",ylabel="Charge (%)")
ax[2].set(title="Total output current",xlabel="Amperes",ylabel="Density")
for a in ax[1:]: a.legend(frameon=False)
plot("data")
# %% md
## 2. Optimize the CNN
Start from the extended spatial network. Train the classifier for eight more epochs with random crops, rotations, reflections and color changes. Keep the original network as a candidate. Compare single views and horizontal averaging on validation macro F1. Require carpet recall at least as high as the existing validation decision where possible.
# %%
base=load("outputs/indoor/extended.keras")
fine=load("outputs/indoor/extended.keras")
for layer in fine.layers[:-1]: layer.trainable=False
fine.layers[-1].trainable=True
fine.compile(optimizer=keras.optimizers.Adam(.00012),loss="sparse_categorical_crossentropy")
print("CNN parameters",fine.count_params())
def predict(m,x):
    return np.concatenate([m(row,training=False).numpy() for row in np.array_split(x,max(1,len(x)//64))])
def stats(y,p):
    return [float(-np.log(np.maximum(1e-7,p[np.arange(len(y)),y])).mean()),float(np.mean(p.argmax(1)==y))]
def classify(p,w):
    return (p[:,1]*w>p[:,0]).astype(int)
def metrics(y,p,w):
    pred=classify(p,w)
    cm=np.zeros((2,2),int)
    np.add.at(cm,(y,pred),1)
    precision=cm.diagonal()/np.maximum(1,cm.sum(0))
    recall=cm.diagonal()/cm.sum(1)
    f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    pos,neg=p[y==1,1],p[y==0,1]
    auc=np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg))
    return dict(accuracy=float((y==pred).mean()),precision=precision.tolist(),recall=recall.tolist(),
                f1=f1.tolist(),macro=float(f1.mean()),auc=float(auc),matrix=cm.tolist())
def cnn_prob(m,x,flip):
    p=predict(m,x)
    return (p+predict(m,x[:,:,::-1,:]))/2 if flip else p
cx,cv=views(tx),views(vx)
history=[]
candidates=[]
def compare(model,epoch):
    for flip in (False,True):
        p=cnn_prob(model,cv,flip)
        for w in (1.,1.25,1.5,1.75,2.):
            candidates.append(dict(epoch=epoch,flip=flip,weight=w,**metrics(vy,p,w)))
compare(base,0)
weights=[base.get_weights()]
for epoch in range(1,9):
    aug=views(tx,rng)
    for ids in np.array_split(rng.permutation(len(ty)),17):
        fine.train_on_batch(aug[ids],ty[ids])
    history.append(stats(ty,predict(fine,cx))+stats(vy,predict(fine,cv)))
    compare(fine,epoch)
    weights.append(fine.get_weights())
floor=next(m for m in candidates if m['epoch']==0 and not m['flip'] and m['weight']==1.75)
choice=max((m for m in candidates if m['recall'][1]>=floor['recall'][1]),key=lambda m:m['macro'])
fine.set_weights(weights[choice['epoch']])
fine.save(out/"floor.keras")
print("Current validation",floor)
print("Selected",choice)
save("cnn_search",candidates)
# %% md
## 3. Optimize the residual MLP
Each pack contributes eight measurements over 300 seconds plus a pack index. Count 0, 1, 2 or 3+ downward updates over the next five minutes. The four probabilities map to charge levels using the battery reporting steps. Routine A supplies chronological training and validation partitions. The selector penalizes missed reserve events and low-charge errors.
# %%
cut=int(len(A)*.8)
train,val=A.iloc[:cut],A.iloc[cut:]
X=bat.features(samples(train,50)[0])
Y=bat.update_targets(train,50)
V,L,F=samples(val,100)
Yv=bat.update_targets(val,100)
print("Pack examples",X.shape,"Update counts",np.bincount(Y),"Validation windows",len(L))
print(pd.DataFrame(X,columns=bat.COLUMNS).describe().round(3).to_string())
old=load(arch/"mlp_residual_44.keras")
def evaluate(m,mode):
    return risk(F.mean(1),L.mean(1),bat.predict(m,V,L,mode))
previous=evaluate(old,"mean")
best=dict(epoch=0,mode="mean",**previous)
saved=old.get_weights()
keras.utils.set_random_seed(44)
rng=np.random.default_rng(44)
trial=build(X,"residual")
trial.optimizer.learning_rate.assign(.001)
traces=[]
search=[]
for ep in range(1,26):
    ids=rng.permutation(len(Y))
    for i in range(0,len(ids),96):
        j=ids[i:i+96]
        trial.train_on_batch(X[j],Y[j])
    traces.append(stats(Y,trial(X,training=False).numpy())+stats(Yv,trial(bat.features(V),training=False).numpy()))
    for mode in ("mean","median"):
        row=dict(epoch=ep,mode=mode,**evaluate(trial,mode))
        search.append(row)
        if row["score"]<best["score"]:
            best,saved=row,trial.get_weights()
trial.set_weights(saved)
trial.save(out/"battery.keras")
print("Previous",previous,"Selected",best)
save("mlp_search",search)
save("curves",dict(cnn=history,mlp=traces))
save("selection",dict(cnn=choice,mlp=best))
# %% md
## 4. Evaluate frozen settings
These benchmarks have been inspected in earlier rounds. The results describe this dataset. Independent buildings and additional discharges are required for external validation.
# %%
cq=views(qx)
p=cnn_prob(fine,cq,choice["flip"])
vision=metrics(qy,p,choice["weight"])
original=metrics(qy,predict(base,cq),1.75)
T,S,U=samples(B,H)
target=U.mean(1)
start=S.mean(1)
def regression(pred):
    e=pred-target
    return dict(mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),
                r2=float(1-(e**2).sum()/((target-target.mean())**2).sum()),
                low_mae=float(np.abs(e[start<=20]).mean()),alerts=risk(target,start,pred)["alerts"])
forecasts={"Hold":start,"Trend":2*start-B.mean_soc_pct.to_numpy()[np.arange(H,len(B)-H,H)-H],
           "Original":bat.predict(old,T,S,"mean"),"Selected":bat.predict(trial,T,S,best["mode"])}
battery={k:regression(v) for k,v in forecasts.items()}
print("CNN",vision,"Original",original,"Always carpet",float(qy.mean()))
print(pd.DataFrame(battery).T.to_string())
save("results",dict(cnn=vision,original=original,battery=battery))
pd.DataFrame(dict(image=names[parts=="test"],truth=qy,carpet_score=p[:,1],predicted=classify(p,choice["weight"]))).to_csv(out/"photos.csv",index=False)
pd.DataFrame(dict(actual=target,**forecasts)).to_csv(out/"forecasts.csv",index=False)
# %% md
## 5. Learning curves, errors and comparisons
The left panels show cross-entropy. The right panels measure the two-class floor decision before weighting and the four-class battery update decision before charge decoding.
# %%
fig,axes=plt.subplots(2,2,figsize=(10,5.3))
for row,(title,hist) in enumerate([("CNN",history),("MLP",traces)]):
    for j in range(2):
        a=axes[row,j]
        for offset,c,label in [(0,navy,"Training"),(2,gold,"Validation")]:
            a.plot(range(1,len(hist)+1),np.array(hist)[:,offset+j],color=c,label=label,lw=2)
        a.set(title=title+[" loss"," accuracy"][j],xlabel="Epoch")
        a.legend(frameon=False,fontsize=8)
plot("learning")
fig,ax=plt.subplots(1,2,figsize=(9.4,3.3),gridspec_kw={"width_ratios":[1,1.7]})
cm=np.array(vision["matrix"])
ax[0].imshow(cm,cmap="Blues",vmin=0)
for (r,c),n in np.ndenumerate(cm): ax[0].text(c,r,str(n),ha="center",va="center",fontsize=16,color="white" if n>40 else navy)
ax[0].set(xticks=[0,1],xticklabels=LABELS,yticks=[0,1],yticklabels=LABELS,xlabel="Predicted",ylabel="Actual",title="Real indoor test")
for key,c in [("Trend",gold),("Selected",teal)]:
    ax[1].plot(range(1,51),forecasts[key]-target,label=key,color=c)
ax[1].axhline(0,color=navy,lw=.6)
ax[1].set(title="Five-minute charge errors",xlabel="Routine B window",ylabel="Prediction minus actual (pp)")
ax[1].legend(frameon=False)
plot("errors")
fig,axes=plt.subplots(2,4,figsize=(9,4.1))
pred=classify(p,choice["weight"])
for i in range(2):
    for a,j in zip(axes[i],np.where((qy==i)&(pred!=i))[0][:4]):
        a.imshow(qx[j]);a.axis("off");a.set_title(LABELS[i]+" as "+LABELS[1-i],fontsize=10)
plot("mistakes")
table=pd.read_csv(arch/"battery_results.csv")
print(table[table.representative][["name","seed","parameters","mae","rmse","low_mae"]].to_string(index=False))
print(pd.read_csv(arch/"terrain_results.csv").iloc[:,:7].to_string(index=False))
# %% md
## 6. Predict a new floor photo
Set photo_path to a JPG or PNG path for a new observation. With no supplied file, the example uses the first test image. Inputs should show tile or carpet. The model cannot detect arbitrary unseen surfaces.
# %%
from PIL import Image as PILImage
photo_path=None
rgb=np.asarray(PILImage.open(photo_path).convert("RGB").resize((96,96))) if photo_path else qx[0]
prob=cnn_prob(load(out/"floor.keras"),views(rgb[None]),choice["flip"])
print("Floor",LABELS[classify(prob,choice["weight"])[0]],"Raw class scores",prob[0])
print("First recorded charge",start[0],"forecast",forecasts["Selected"][0],"actual",target[0])
np.testing.assert_allclose(bat.predict(load(out/"battery.keras"),T,S,best["mode"]),forecasts["Selected"],atol=1e-5)
# %% md
## 7. Transfer check in the villa
Use only the development camera positions here. The final route is checked independently with the deployed model. A comparison against the original camera model helps identify domain shift.
# %%
import base64,re
html=Path("outputs/casa_autonoma/floor-check.html").read_text(encoding="utf8")
rows=json.loads(re.search(r'<pre id="report">(.*?)</pre>',html)[1])
rx=np.stack([np.frombuffer(base64.b64decode(r["rgb"]),np.uint8).reshape(32,32,3) for r in rows])
ry=np.array([LABELS.index(r["label"]) for r in rows])
dev={"original":metrics(ry,predict(base,rx),1.75),"candidate":metrics(ry,cnn_prob(fine,rx,choice["flip"]),choice["weight"])}
print(dev)
save("camera_dev",dev)
