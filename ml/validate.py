import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort
from ml.data import FEATURES,TARGET
from ml.train import metrics,predict

def session(path,provider='CPUExecutionProvider',threads=1):
    if provider not in ort.get_available_providers(): raise RuntimeError(f'{provider} unavailable; no fabricated GPU result')
    opts=ort.SessionOptions(); opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(path),sess_options=opts,providers=[provider])
    if provider not in sess.get_providers(): raise RuntimeError(f'Failed to initialize {provider}')
    return sess

def run(sess,x): return sess.run(['probability'],{'features':x})[0].ravel()

def validate(model_dir,test):
    folder=Path(model_dir); df=pd.read_csv(test); x=df[FEATURES].to_numpy(np.float32); y=df[TARGET]
    with (folder/'model.pkl').open('rb') as f: base=predict(pickle.load(f),x)
    results={'original':metrics(y,base)}
    for name,file,tol in [('onnx','model.onnx',1e-5),('int8','model.int8.onnx',0.08)]:
        onnx.checker.check_model(onnx.load(str(folder/file))); p=run(session(folder/file),x)
        assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        err=float(np.max(np.abs(p-base))); m=metrics(y,p)
        results[name]={**m,'max_abs_error':err,'mean_abs_error':float(np.mean(np.abs(p-base))),'decision_agreement':float(np.mean((p>=.5)==(base>=.5))),'bytes':(folder/file).stat().st_size}
        assert err<=tol,(name,err); assert m['roc_auc']>=results['original']['roc_auc']-.02
    results['original']['bytes']=(folder/'model.pkl').stat().st_size
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='models/a');p.add_argument('--test',default='data/reference.csv');p.add_argument('--out',default='reports/validation.json');a=p.parse_args();r=validate(a.model,a.test);Path(a.out).parent.mkdir(exist_ok=True);Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
