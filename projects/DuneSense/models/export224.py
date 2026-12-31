"""Export a single-file RGB-to-margin model for the smallest perfect-validation CNN."""
import json
import numpy as np
from models.transfer224 import keras,encoder,OUT
from models.texture_head import dataset,rank,refit,stat,read,describe,fit_head
K=keras.ops

def build():
    rows=json.loads((OUT/"MobileNetV2_validation.json").read_text())
    spec=max(rows,key=rank)
    assert spec["accuracy"]==1 and not spec['flip'] and spec['mode']=='all'
    (OUT/'locked.json').write_text(json.dumps(spec,indent=2))
    margins,w,b=refit(spec)
    y,split=dataset()
    np.savez_compressed(OUT/'split.npz',y=y,split=split)
    val=split=='validation'
    train=split=='train'
    test=split=='test'
    x=describe(read('MobileNetV2_normal'),'all')
    control,offset=fit_head(x[train],np.random.default_rng(42).permutation(y[train]),spec['alpha'])
    shuffled=stat(y[val],x[val]@control+offset)
    net=encoder(spec['name'])
    inputs=keras.Input(shape=(224,224,3),dtype='float32',name='rgb_pixels')
    features=net(keras.layers.Rescaling(1/127.5,offset=-1)(inputs),training=False)
    blocks=[]
    for layer in features:
        mean,var=K.moments(layer,axes=(1,2))
        for a in (mean,K.sqrt(var+1e-8)):
            # Match the half precision feature cache before normalizing.
            a=K.cast(K.cast(a,'float16'),'float32')
            z=K.sign(a)*K.sqrt(K.abs(a))
            blocks.append(K.normalize(z,axis=-1))
    z=K.normalize(K.concatenate(blocks,axis=-1),axis=-1)
    dense=keras.layers.Dense(1,name="carpet_margin")
    model=keras.Model(inputs,dense(z))
    dense.set_weights([w[:,None],np.array([b],np.float32)])
    path=OUT/'DuneSense224.keras'
    model.save(path)
    loaded=keras.models.load_model(path,compile=False)
    photos=np.load(OUT/'rgb.npy',mmap_mode='r')
    np.savez_compressed(OUT/'heldout.npz',x=photos[test])
    def infer(images):
        return np.concatenate([loaded(batch,training=False).numpy().reshape(-1) for batch in np.array_split(images,10)])
    actual=infer(photos[test])
    assert np.array_equal(actual>0,margins[test]>0)
    results=dict(spec=spec,real=stat(y[test],actual),shuffled=shuffled,parameters=model.count_params(),
                 max_delta=float(np.max(abs(margins[test]-actual))))
    print(results)
    (OUT/'verified.json').write_text(json.dumps(results,indent=2))
    for name,arr in [('dim',photos[test]*.6),('rotated',np.rot90(photos[test],axes=(1,2)))]:
        results[name]=stat(y[test],infer(arr.astype('uint8')))
        print(name,results[name])
    (OUT/'stress.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':build()
