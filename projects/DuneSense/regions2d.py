"""Extract one maximally inscribed square per floor class per COCO-Stuff test scene."""
import io, argparse, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import pyarrow.parquet as pq

parser=argparse.ArgumentParser()
parser.add_argument("split",choices=["train","test","fit","cal","blind"])
split=parser.parse_args().split
source=pq.ParquetFile(f"data/raw/coco-{split}.parquet")
out=Path("outputs/advanced/phase2d")
counts=np.zeros(256,int)
crops=[]
scenes=[]
for batch in source.iter_batches(32):
    for row in batch.to_pylist():
        mask=np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
        counts[np.unique(mask)]+=1
        for value in (101,117,118):
            if not (mask==value).any(): continue
            d=cv2.distanceTransform(np.pad((mask==value).astype("uint8"),1),cv2.DIST_C,3)
            y,x=np.unravel_index(d.argmax(),d.shape)
            r=int(d[y,x])-1
            if r<16: continue
            image=np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
            assert image.shape[:2]==mask.shape
            patch=image[y-1-r:y+r,x-1-r:x+r]
            assert (mask[y-1-r:y+r,x-1-r:x+r]==value).all()
            scenes.append(hashlib.sha256(row['image']['bytes']).hexdigest())
            crops.append((value,cv2.resize(patch,(224,224))))
print("missing",np.where(counts[:183]==0),"ends",counts[[0,1,181,182,255]])
print("counts",[(v,sum(k==v for k,_ in crops)) for v in (101,117,118)])
np.savez(out/f"regions-{split}.npz",x=np.stack([x for _,x in crops]),ids=[k for k,_ in crops],scenes=scenes)
