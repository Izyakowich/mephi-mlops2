"""Measured latencies, throughput; no GPU fallback or invented numbers."""
import argparse, json, pickle, platform, time, os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ml.train import predict
from ml.data import FEATURES
import pandas as pd
from ml.validate import session,run

def main():
    p=argparse.ArgumentParser();p.add_argument('--provider',default='CPUExecutionProvider');p.add_argument('--threads',type=int,default=1);p.add_argument('--iterations',type=int,default=200);p.add_argument('--out',default='reports/benchmark-cpu.json');a=p.parse_args()
    root=Path('models/a'); rows=[]; rng=np.random.default_rng(42); sample=pd.read_csv('data/reference.csv')[FEATURES].to_numpy(np.float32)
    methods={}
    if a.provider=='CPUExecutionProvider':
        with (root/'model.pkl').open('rb') as f: bundle=pickle.load(f)
        methods['sklearn']=lambda x: predict(bundle,x)
    methods['onnx']=lambda x,s=session(root/'model.onnx',a.provider,a.threads):run(s,x)
    if a.provider=='CPUExecutionProvider': methods['int8']=lambda x,s=session(root/'model.int8.onnx',a.provider,a.threads):run(s,x)
    with threadpool_limits(limits=a.threads):
        for batch in (1,32,256):
            x=sample[rng.integers(0,len(sample),size=batch)]
            for name,fn in methods.items():
                for _ in range(30):fn(x)
                ts=[]
                for _ in range(a.iterations):
                    t=time.perf_counter_ns();fn(x);ts.append((time.perf_counter_ns()-t)/1e6)
                rows.append(dict(model=name,batch=batch,p50_ms=float(np.percentile(ts,50)),p95_ms=float(np.percentile(ts,95)),p99_ms=float(np.percentile(ts,99)),samples_per_s=1000*batch/float(np.mean(ts))))
    report=dict(provider=a.provider,threads=a.threads,host=platform.platform(),processor=platform.processor(),logical_cpu=os.cpu_count(),iterations=a.iterations,results=rows)
    Path(a.out).parent.mkdir(exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
