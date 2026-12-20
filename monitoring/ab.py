"""Offline delayed-label A/B demonstration; do not make real credit decisions."""
from pathlib import Path
import json
import pandas as pd,numpy as np
from ml.data import FEATURES,TARGET
from ml.train import metrics
from ml.validate import run,session
from backend.app import variant

def main():
    df=pd.read_csv('data/reference.csv'); groups=np.array([variant(f'demo-{i}',50) for i in range(len(df))]);out={}
    for v in ('a','b'):
        d=df.loc[groups==v]; x=d[FEATURES].to_numpy(np.float32);p=run(session(f'models/{v}/model.int8.onnx'),x)
        out[v]={'count':len(d),'version':json.loads(Path(f'models/{v}/metadata.json').read_text())['version'],**metrics(d[TARGET],p)}
    Path('reports/ab.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
