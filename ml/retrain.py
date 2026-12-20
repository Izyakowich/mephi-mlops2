"""Independent, repeatable retraining gate (also called by Airflow)."""
from pathlib import Path
import hashlib,json
import pandas as pd,numpy as np
from ml.data import FEATURES,TARGET
from ml.train import metrics,train
from ml.validate import validate,run,session
from monitoring.drift import check

def should_train():
    drift=check('data/reference.csv','data/current.csv','models/a/model.int8.onnx','reports')
    digest=hashlib.sha256(Path('data/fresh_train.csv').read_bytes()).hexdigest()
    accepted=Path('models/candidate/accepted.json')
    if accepted.exists() and json.loads(accepted.read_text())['data_sha256']==digest:return False
    return bool(drift['data_drift'] or drift['performance_decay'] or drift['concept_drift_proxy'] or digest!=json.loads(Path('models/a/metadata.json').read_text())['data_sha256'])

def train_candidate():
    Path('models/candidate/accepted.json').unlink(missing_ok=True)
    return train('data/fresh_train.csv','data/fresh_test.csv','models/candidate',44)

def gate(meta):
    try:
        v=validate('models/candidate','data/fresh_test.csv')
    except (AssertionError,RuntimeError) as exc:
        Path('reports').mkdir(exist_ok=True)
        Path('reports/retraining.json').write_text(json.dumps({**meta,'passed':False,'reason':str(exc)},indent=2))
        raise
    d=pd.read_csv('data/fresh_test.csv');x=d[FEATURES].to_numpy(np.float32)
    old=metrics(d[TARGET],run(session('models/a/model.int8.onnx'),x));new=v['int8']
    result={**meta,'baseline':old,'candidate':new,'passed':bool(new['roc_auc']>=max(.65,old['roc_auc']-.01) and new['log_loss']<=old['log_loss']+.02)}
    Path('reports').mkdir(exist_ok=True);Path('reports/retraining.json').write_text(json.dumps(result,indent=2))
    if not result['passed']:raise RuntimeError('Model quality gate failed; production unchanged')
    Path('models/candidate/accepted.json').write_text(json.dumps(result,indent=2));return meta['version']

if __name__=='__main__':
    if should_train():print('Accepted version:',gate(train_candidate()))
    else:print('No new data or drift trigger')
