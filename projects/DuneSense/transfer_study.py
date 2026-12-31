# %% md
## 8. High-resolution transfer learning on real indoor photographs

We returned to the original photographs and decoded full images before resizing to 224 × 224 RGB. The split and labels are identical to section 1. The new model runs in Python. The browser retains the 32 × 32 spatial CNN and the battery model.

For each ImageNet backbone, we collected spatial means and standard deviations from four blocks. A signed square root and L2 normalization balance the blocks. The classifier fits tile as −1 and carpet as +1 using ridge regression on centered descriptors. The sign of the output determines the class. The value is a margin, not a probability.

To rebuild all cached features from the authors' archive, run the modules described in FINAL.md. The included cached MobileNetV2 features let us train and verify the selected head offline. Architecture comparisons use saved validation logs. Each backbone has three feature sets, three penalties and single or mirrored views.
# %%
from models.texture_head import OUT as advanced,select,refit,dataset,stat,read,describe,fit_head
from models.floor_audit import audit
import pandas as pd
import json
import numpy as np
from tensorflow import keras
from PIL import Image as PILImage
import matplotlib.pyplot as plt
leaders,winner=select()
print(pd.DataFrame(leaders).T[["mode","flip","alpha","correct","n","macro","mse"]].to_string())
chosen=leaders[winner]
locked=json.loads((advanced/"locked.json").read_text())
assert chosen==locked
print("Selected",winner)
# %% md
The validation rule maximizes macro F1. Ties within a backbone favor one view, then lower validation mean squared margin error. Equal macro F1 across backbones favors the smaller network. Multiple models can tie on this small validation set. Only the selected architecture receives a final real-photo test here.
# %%
y224,split224=dataset()
margins,coef,intercept=refit(chosen)
held=split224=="test"
test224=stat(y224[held],margins[held])
print("Cached-feature test",test224)
print("Classifier input width",coef.size)
print("Appearance group check",audit())
# %% md
## 9. Reload the complete Keras model and check RGB predictions
The file accepts batches of raw RGB data on a 0–255 scale. The archive includes the 149 held-out 224-pixel inputs. No file names, room identifiers or labels enter the network.
# %%
mobile=keras.models.load_model(advanced/"DuneSense224.keras",compile=False)
with np.load(advanced/"heldout.npz") as f:
    pixels=f["x"]
assert pixels.shape==(held.sum(),224,224,3)
pred224=np.concatenate([mobile(z,training=False).numpy().ravel() for z in np.array_split(pixels,10)])
assert np.array_equal(pred224>0,margins[held]>0)
print("Reloaded",stat(y224[held],pred224),"Parameters",mobile.count_params())
photo224=None  # Replace with your own path to a tile or carpet photo.
if photo224:
    import cv2
    frame=cv2.resize(cv2.imread(str(photo224)),(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1]
else:
    frame=pixels[0]
value=mobile(frame[None],training=False).numpy().item()
print("Prediction","CARPET" if value>0 else "TILE","Margin",round(value,4))
# %% md
## 10. Stress tests and interpretation
The extra tests reuse transformed copies of test images. The grouped score retrains five heads on disjoint appearance clusters, using 40 unsupervised clusters of fixed ImageNet features. It is a sensitivity analysis. No building identifiers were available. Previously inspected test images and related photographs limit claims about new environments.
# %%
stress=json.loads((advanced/"stress.json").read_text())
groups=json.loads((advanced/"audit.json").read_text())
cases=["Original test","60% brightness","90° rotation","Grouped folds"]
values=[stress[k]["accuracy"]*100 for k in ["real","dim","rotated"]]+[groups["grouped"]["accuracy"]*100]
print("Shuffled training labels, validation accuracy",stress["shuffled"]["accuracy"])
print("Maximum train/test cosine similarity",groups["max_similarity"])
fig,ax=plt.subplots(1,2,figsize=(10,3.1),gridspec_kw={"width_ratios":[1.6,1]})
ax[0].barh(cases,values,color=["#00796B","#4D8999","#4D8999","#17324b"])
ax[0].set(xlim=(0,109),xlabel="Accuracy (%)",title="MobileNetV2 checks")
ax[0].invert_yaxis()
for j,v in enumerate(values):ax[0].text(v-2,j,f"{v:.1f}%",color="white",ha="right",va="center",fontweight="bold")
ax[1].imshow(test224["matrix"],cmap="Blues",vmin=0)
for (i,j),v in np.ndenumerate(test224["matrix"]):
    ax[1].text(j,i,str(v),ha="center",va="center",fontsize=17,color="white" if v else "#17324b")
ax[1].set(xticks=[0,1],xticklabels=["Tile","Carpet"],yticks=[0,1],yticklabels=["Tile","Carpet"],title="Real test photos",xlabel="Predicted",ylabel="Actual")
plot("transfer")
# %% md
The model cleared 95% on the named benchmark and on the grouped diagnostic. The data contain repeated visual environments. A future study should collect photos from unseen buildings. The virtual camera benchmark and the real-photo benchmark measure different tasks. The high-resolution model is for real-photo inference. The MLP and browser controller remain unchanged.
