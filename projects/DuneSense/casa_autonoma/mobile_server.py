"""Local-only MobileNetV2 inference for the villa. Run with --open for the dashboard."""
import os, sys, time, json, webbrowser, hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import urlsplit
os.environ.update(TF_NUM_INTRAOP_THREADS='3', TF_NUM_INTEROP_THREADS='1', TF_CPP_MIN_LOG_LEVEL='2')
import numpy as np
import tensorflow as tf
HERE=Path(__file__).resolve().parent
ORIGIN='http://127.0.0.1:8767'
FILES={'/'+name:HERE/name for name in ('index.html','villa.css','sim.js','villa.js','neural.js','neural-data.js','app.js','mobile.js','vendor/three.min.js','compare.html','stress.html','battery-extra.js')}
model=tf.keras.models.load_model(HERE.parent/'outputs/advanced/DuneSense224.keras',compile=False)
lock=Lock()
@tf.function(input_signature=[tf.TensorSpec([1,224,224,3],tf.float32)])
def predict(x):
    return model(x,training=False)
base=HERE.parent/'outputs/advanced'
lite=None
if (base/'mobile-fp32.tflite').is_file() and (base/'lite-test.json').is_file():
    check=json.loads((base/'lite-test.json').read_text())
    if check['changed']==0 and check['correct']==[149,149] and (base/'mobile-fp32.tflite').stat().st_mtime >= (base/'DuneSense224.keras').stat().st_mtime:
        lite=tf.lite.Interpreter(model_path=str(base/'mobile-fp32.tflite'),num_threads=3)
        lite.allocate_tensors()
        inp=lite.get_input_details()[0]['index']
        out=lite.get_output_details()[0]['index']
def infer(x):
    if lite is None:return predict(x).numpy().item()
    lite.set_tensor(inp,x);lite.invoke()
    return lite.get_tensor(out).item()
infer(np.zeros((1,224,224,3),np.float32))
candidate=None
new=base/'phase2c'
if (new/'locked.json').exists() and (new/'candidate.tflite').exists():
    meta=json.loads((new/'locked.json').read_text())
    blob=(new/'candidate.tflite').read_bytes()
    if hashlib.sha256(blob).hexdigest()!=meta['sha256']:raise RuntimeError('Model/calibration mismatch')
    candidate=tf.lite.Interpreter(model_content=blob,num_threads=2)
    candidate.allocate_tensors()
    ci=candidate.get_input_details()[0]['index']
    co=candidate.get_output_details()[0]['index']
head_path=base/'phase2e/calibrated.npz'
scale=None
if '--calibrated' in sys.argv:
    report=HERE.parent/'phase2d-results/phase2e.json'
    if hashlib.sha256(head_path.read_bytes()).hexdigest()!=json.loads(report.read_text())['sha256']:
        raise ValueError('Phase 2E weights do not match the evaluation')
    with np.load(head_path) as head:
        scale=float(head['scale'])
        if not .25<=scale<=32:raise ValueError('Invalid calibration')
else:
    head_path=base/'phase2d/mixed.npz'
multi=None
if head_path.is_file():
    with np.load(head_path) as head:
        assert head['labels'].tolist()==['carpet','tiles','wood']
        multi=tf.keras.Model(model.inputs,model.layers[-1].input)
        weights,bias=head['w'],head['b']
        assert weights.shape==(multi.output_shape[-1],3) and bias.shape==(3,)
        assert np.isfinite(weights).all() and np.isfinite(bias).all()

    @tf.function
    def classify_three(x):
        return multi([x],training=False)@weights+bias
    classify_three(np.zeros((1,224,224,3),np.float32))

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,body,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        f=FILES.get(urlsplit(self.path).path)
        if self.headers.get('Host')!=ORIGIN[7:] or not f or not f.is_file():
            return self.send_error(404)
        self.send(f.read_bytes(),{'.js':'application/javascript','.html':'text/html','.css':'text/css'}[f.suffix]+'; charset=utf-8')
    def do_POST(self):
        if self.headers.get('Host')!=ORIGIN[7:] or self.headers.get('Origin')!=ORIGIN or self.path not in ('/predict','/audit','/candidate','/multi'):
            return self.send_error(403)
        size=224*224*3
        if self.headers.get('Content-Length')!=str(size):return self.send_error(400)
        raw=self.rfile.read(size)
        if len(raw)!=size:return self.send_error(400)
        x=np.frombuffer(raw,dtype=np.uint8).reshape(1,224,224,3).astype('float32')
        with lock:
            start=time.perf_counter()
            confidence=None
            if self.path=='/multi':
                if multi is None:return self.send_error(503)
                scores=classify_three(x).numpy()[0]
                if scale is not None:
                    confidence=float(1/np.exp((scores-scores.max())*scale).sum())
                order=np.argsort(scores)
                result=dict(confidence=confidence,label=['CARPET','TILE','WOOD'][order[-1]],
                            margin=float(scores[order[-1]]-scores[order[-2]]),
                            ms=1000*(time.perf_counter()-start),engine='Keras')
                return self.send(json.dumps(result,allow_nan=False).encode(),'application/json')
            if self.path=='/candidate':
                if candidate is None:return self.send_error(503)
                candidate.set_tensor(ci,x);candidate.invoke()
                margin=float(candidate.get_tensor(co).item())
                confidence=float(1/(1+np.exp(-abs(margin)*meta['scale'])))
            else:margin=float(infer(x))
            ms=1000*(time.perf_counter()-start)
            ref=float(predict(x).numpy().item()) if self.path=='/audit' else None
        self.send(json.dumps(dict(margin=margin,confidence=confidence,ms=ms,reference=ref,engine='Lite' if lite else 'Keras'),allow_nan=False).encode(),'application/json')
if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',8767),Handler) as server:
        mode='multi' if scale is not None else 'live'
        url=ORIGIN+f'/index.html?cnn={mode}&film=1#delivery'
        print(url,flush=True)
        if '--open' in sys.argv:webbrowser.open(url)
        server.serve_forever()
