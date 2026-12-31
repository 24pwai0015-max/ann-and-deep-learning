"""Cache label-free feature maps from verified Keras ImageNet models."""
import os,sys,hashlib,shutil,time
from pathlib import Path
from models.floor224 import OUT
os.environ.setdefault("KERAS_HOME",str(OUT/"keras"))
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import tensorflow as tf
from tensorflow import keras
import numpy as np
APP=keras.applications
SPECS={
 "MobileNetV2":("mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5","f1a68526548f7541cda07e19ba6c85f4",["block_5_add","block_12_add","block_15_add","out_relu"]),
 "EfficientNetB0":("efficientnetb0_official.h5","50bc09e76180e00e4465e1a485ddc09d",["block3b_add","block5c_add","block6d_add","top_activation"]),
 "ResNet50":("resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5","4d473c1dd8becc155b73f8504c6f6626",["conv2_block3_out","conv3_block4_out","conv4_block6_out","conv5_block3_out"])}
def encoder(name):
    filename,digest,layers=SPECS[name]
    path=OUT/filename
    weights='imagenet'
    if path.exists():
        assert hashlib.md5(path.read_bytes()).hexdigest()==digest
        if name=='EfficientNetB0':
            cache=Path(os.environ["KERAS_HOME"])/"models"
            cache.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(path,cache/'efficientnetb0_notop.h5')
        else: weights=str(path)
    net=getattr(APP,name)(include_top=False,input_shape=(224,224,3),weights=weights)
    net.trainable=False
    return keras.Model(net.input,[net.get_layer(k).output for k in layers])
def extract(name,x):
    net=encoder(name)
    @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.uint8)])
    def embed(z):
        z=tf.cast(z,tf.float32)
        if name=='MobileNetV2':z=APP.mobilenet_v2.preprocess_input(z)
        if name=='ResNet50':z=APP.resnet.preprocess_input(z)
        features=[]
        for a in net(z,training=False):
            mean,var=tf.nn.moments(a,[1,2])
            features.append(tf.concat([mean,tf.sqrt(var+1e-8)],1))
        return features
    clock=time.perf_counter()
    parts=[]
    for i in range(0,len(x),16):
        batch=embed(x[i:i+16])
        parts.append([t.numpy() for t in batch])
        if i%320==0: print(name,i,round(time.perf_counter()-clock,1),flush=True)
    return [np.concatenate(group) for group in zip(*parts)]
if __name__=="__main__":
    x=np.load(OUT/'rgb.npy',mmap_mode='r')
    assert x[-1].any()
    for name in sys.argv[1:] or SPECS:
        for aug in ['normal','flip']:
            dst=OUT/f'{name}_{aug}.npz'
            if dst.exists():continue
            z=extract(name,x if aug=='normal' else x[:,:,::-1,:])
            np.savez(dst,*[v.astype('float16') for v in z])
            print(dst,flush=True)
            keras.backend.clear_session()
