"""Check the original release against the mirror without changing training or model selection."""
from models.floor224 import OUT,PROCESSED,RAW
import hashlib,cv2,json
from zipfile import ZipFile
import numpy as np
def check():
    f=OUT/'indoor-full.zip'
    with f.open('rb') as stream:
        assert hashlib.file_digest(stream,'md5').hexdigest()=='02abe4107b6a5b484ca2660655d6e982'
    tree=json.loads((RAW/'indoor-tree.json').read_bytes())
    known={r['sha'] for r in tree['tree']}
    old=np.load(PROCESSED/'indoor.npz')['x']
    photos=[]
    names=[]
    released=0
    with ZipFile(f) as z:
        for name in z.namelist():
            if not name.lower().endswith(('.jpg','.jpeg','.png')) or '/wood/' in name.lower():continue
            if not any(k in name.lower() for k in ('/carpet/','/tiles/')):continue
            released+=1
            b=z.read(name)
            h=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
            if h in known: continue
            known.add(h)
            rgb=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            sm=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA)
            def thumb(x):return x.reshape(-1,24,4,24,4,3).mean((2,4),dtype='float32')
            if not photos: small=thumb(old)
            a=thumb(sm)
            if np.min(np.mean((small-a)**2,axis=(1,2,3)))<=9:continue
            small=np.concatenate([small,a])
            names.append(name)
            photos.append(cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA))
    print('Release records',released,'New unique',len(names),names[:3])
    result=dict(release= released,extra=len(names),names=names)
    if photos:
        from models.transfer224 import keras
        m=keras.models.load_model(OUT/'DuneSense224.keras',compile=False)
        s=np.concatenate([m(np.stack(photos[i:i+16]),training=False).numpy().ravel() for i in range(0,len(photos),16)])
        y=np.array(['/carpet/' in k.lower() for k in names])
        result.update(correct=int(((s>0)==y).sum()),carpet=int(y.sum()))
        print('Correct',result['correct'],'carpet',result['carpet'])
    (OUT/'supplement.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':check()
