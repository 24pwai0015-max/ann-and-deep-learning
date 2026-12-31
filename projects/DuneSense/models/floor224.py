"""Prepare the exact audited split from the original RGB photographs at 224 pixels."""
from pathlib import Path
from zipfile import ZipFile
import json,hashlib
import cv2
import numpy as np
from config import RAW,PROCESSED,ROOT

OUT=ROOT/'outputs/advanced'
def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    with np.load(PROCESSED/'indoor.npz') as data:
        names=data['names']
    tree=json.loads((RAW/'indoor-tree.json').read_bytes())
    hashes={r['path']:r['sha'] for r in tree['tree']}
    x=np.lib.format.open_memmap(OUT/'rgb.npy',mode='w+',dtype=np.uint8,shape=(len(names),224,224,3))
    with ZipFile(RAW/'floors-main.zip') as z:
        lookup={s.split('/Dataset/',1)[-1]:s for s in z.namelist()}
        for i,name in enumerate(names):
            b=z.read(lookup[name])
            assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==hashes[name]
            raw=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
            x[i]=cv2.resize(raw,(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1]
            if i%200==0:print('Photo',i)
    x.flush()
    print(x.shape)
if __name__=='__main__':prepare()
