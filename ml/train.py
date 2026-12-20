"""Train a new dense neural network and export the complete preprocessing + probability graph."""
import argparse, json, hashlib, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from ml.data import FEATURES, TARGET, INPUT_DIM, engineer, DERIVED

def fit(data, seed=42):
    x = data[FEATURES].to_numpy(dtype=np.float32)
    x=engineer(x)
    scaler = StandardScaler().fit(x)
    model = MLPClassifier(hidden_layer_sizes=(64,32), activation='relu', solver='adam', max_iter=100, early_stopping=True, random_state=seed)
    model.fit(np.clip(scaler.transform(x),-8,8), data[TARGET]); return scaler, model

def predict(bundle,x):
    scaler,model=bundle
    return model.predict_proba(np.clip(scaler.transform(engineer(x)),-8,8))[:,1].astype(np.float32)

def metrics(y,p):
    return {'roc_auc':float(roc_auc_score(y,p)), 'pr_auc':float(average_precision_score(y,p)), 'log_loss':float(log_loss(y,p))}

def export(bundle,path):
    import onnx
    from onnx import helper as h, TensorProto as T, numpy_helper as nh
    scaler,model=bundle
    def tensor(name,value): return nh.from_array(np.asarray(value,dtype=np.float32),name)
    init=[tensor('mean',scaler.mean_),tensor('scale',scaler.scale_),tensor('zero',0),tensor('one',1),tensor('clip_min',-8),tensor('clip_max',8)]
    for name,ids in [('delay_idx',range(1,7)),('bill_idx',range(7,13)),('pay_idx',range(13,19)),('limit_idx',[0]),('axis',[1])]:init.append(nh.from_array(np.array(list(ids),dtype=np.int64),name))
    nodes=[h.make_node('Gather',['features',idx],[name],axis=1) for idx,name in [('delay_idx','delay'),('bill_idx','bill'),('pay_idx','pay'),('limit_idx','limit')]]
    nodes.extend([h.make_node('ReduceMean',['bill'],['avg_bill'],axes=[1],keepdims=1),h.make_node('ReduceMean',['pay'],['avg_pay'],axes=[1],keepdims=1),h.make_node('ReduceMax',['delay'],['max_delay'],axes=[1],keepdims=1),h.make_node('Greater',['delay','zero'],['late']),h.make_node('Cast',['late'],['late_float'],to=T.FLOAT),h.make_node('ReduceSum',['late_float','axis'],['n_late'],keepdims=1),h.make_node('Div',['avg_bill','limit'],['util']),h.make_node('ReduceSum',['bill','axis'],['total_bill'],keepdims=1),h.make_node('ReduceSum',['pay','axis'],['total_pay'],keepdims=1),h.make_node('Greater',['total_bill','zero'],['bill_positive']),h.make_node('Where',['bill_positive','total_bill','one'],['safe_bill']),h.make_node('Div',['total_pay','safe_bill'],['raw_ratio']),h.make_node('Where',['bill_positive','raw_ratio','zero'],['ratio']),h.make_node('Concat',['features','avg_bill','avg_pay','max_delay','n_late','util','ratio'],['engineered'],axis=1),h.make_node('Sub',['engineered','mean'],['centered']),h.make_node('Div',['centered','scale'],['unclipped']),h.make_node('Clip',['unclipped','clip_min','clip_max'],['normalized'])])
    prev='normalized'
    for i,(w,b) in enumerate(zip(model.coefs_,model.intercepts_)):
        init.extend([tensor(f'w{i}',w),tensor(f'b{i}',b)])
        nodes.extend([h.make_node('MatMul',[prev,f'w{i}'],[f'm{i}']),h.make_node('Add',[f'm{i}',f'b{i}'],[f'z{i}'])])
        prev=f'a{i}'
        nodes.append(h.make_node('Sigmoid' if i==len(model.coefs_)-1 else 'Relu',[f'z{i}'],[prev]))
    nodes.append(h.make_node('Identity',[prev],['probability']))
    graph=h.make_graph(nodes,'credit_mlp',[h.make_tensor_value_info('features',T.FLOAT,[None,INPUT_DIM])],[h.make_tensor_value_info('probability',T.FLOAT,[None,1])],initializer=init)
    net=h.make_model(graph,opset_imports=[h.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(net); onnx.save(net,str(path))

def train(train_path, test_path, out, seed=42):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(train_path); test=pd.read_csv(test_path)
    bundle=fit(df,seed)
    with (out/'model.pkl').open('wb') as f: pickle.dump(bundle,f)
    export(bundle,out/'model.onnx')
    quantize_dynamic(str(out/'model.onnx'),str(out/'model.int8.onnx'),weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=['MatMul'])
    metadata={'version':hashlib.sha256((out/'model.int8.onnx').read_bytes()).hexdigest()[:16], 'data_sha256':hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),'features':FEATURES,'engineered_features':DERIVED,'metrics':metrics(test[TARGET],predict(bundle,test[FEATURES].to_numpy(np.float32)))}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)); return metadata

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--train',default='data/train.csv'); p.add_argument('--test',default='data/reference.csv'); p.add_argument('--out',default='models/a'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); print(train(a.train,a.test,a.out,a.seed))
