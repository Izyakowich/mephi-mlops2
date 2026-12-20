import argparse,json,os
from pathlib import Path
import pandas as pd,numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from ml.data import FEATURES,TARGET
from ml.validate import run,session
from ml.train import metrics

def check(reference,current,model,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(reference);cur=pd.read_csv(current)
    report=Report(metrics=[DataDriftPreset(drift_share=0.2)]);report.run(reference_data=ref[FEATURES],current_data=cur[FEATURES]);report.save_html(str(output/'drift.html'))
    details=report.as_dict(); drift=next(x['result'] for x in details['metrics'] if 'share_of_drifted_columns' in x['result']); result={'drift_share':float(drift['share_of_drifted_columns']),'data_drift':bool(drift['dataset_drift']),'concept_drift_proxy':None,'performance_decay':None}
    sess=session(model)
    if TARGET in cur and cur[TARGET].nunique()==2:
        rp=run(sess,ref[FEATURES].to_numpy(np.float32));cp=run(sess,cur[FEATURES].to_numpy(np.float32));rm=metrics(ref[TARGET],rp);cm=metrics(cur[TARGET],cp)
        result.update(reference=rm,current=cm,auc_drop=rm['roc_auc']-cm['roc_auc'],performance_decay=bool(rm['roc_auc']-cm['roc_auc']>.05),concept_drift_proxy=bool(cm['log_loss']-rm['log_loss']>.08))
    (output/'drift.json').write_text(json.dumps(result,indent=2))
    if os.getenv('PUSHGATEWAY_URL'):
        from prometheus_client import CollectorRegistry,Gauge,push_to_gateway
        registry=CollectorRegistry()
        Gauge('scoring_drift_share','Share of shifted features',registry=registry).set(result['drift_share'])
        if 'auc_drop' in result: Gauge('scoring_auc_drop','AUC degradation',registry=registry).set(result['auc_drop'])
        push_to_gateway(os.environ['PUSHGATEWAY_URL'],job='credit-drift',registry=registry)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',default='data/reference.csv');p.add_argument('--current',default='data/current.csv');p.add_argument('--model',default='models/a/model.int8.onnx');p.add_argument('--out',default='reports');a=p.parse_args();print(check(a.reference,a.current,a.model,a.out))
