"""Reconstruct the binary base from released feature data and Keras ImageNet weights."""
import json
import numpy as np
from tensorflow import keras
from models.texture_head import OUT, refit

def encoder():
    path=OUT/"mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
    net=keras.applications.MobileNetV2(include_top=False,input_shape=(224,224,3),
        weights=str(path) if path.exists() else "imagenet")
    net.trainable=False
    return keras.Model(net.input,[net.get_layer(k).output for k in
        ("block_5_add","block_12_add","block_15_add","out_relu")])

K=keras.ops
def build():
    spec=json.loads((OUT/"locked.json").read_text())
    _,w,b=refit(spec)
    net=encoder()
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

if __name__=="__main__":
    build()
