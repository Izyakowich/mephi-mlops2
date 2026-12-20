"""Use the original repo's preprocessed UCI splits, without protected/demographic features."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES=['LIMIT_BAL','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6',*[f'BILL_AMT{i}' for i in range(1,7)],*[f'PAY_AMT{i}' for i in range(1,7)]]
TARGET='default.payment.next.month'
INPUT_DIM=len(FEATURES)
DERIVED=['AVG_BILL_AMT','AVG_PAY_AMT','MAX_DELAY','NUM_LATE_PAYMENTS','CREDIT_UTILIZATION','PAYMENT_TO_BILL_RATIO']

def engineer(x):
    """Six financial features reused from CreditFeatureEngineer; invalid ratios map to zero."""
    x=np.asarray(x,np.float32); delay=x[:,1:7]; bill=x[:,7:13]; pay=x[:,13:19]
    avg_bill=bill.mean(axis=1,keepdims=True);avg_pay=pay.mean(axis=1,keepdims=True)
    util=avg_bill/x[:,0:1]; total_bill=bill.sum(axis=1,keepdims=True); total_pay=pay.sum(axis=1,keepdims=True)
    ratio=np.divide(total_pay,total_bill,out=np.zeros_like(total_pay),where=total_bill>0)
    return np.concatenate([x,avg_bill,avg_pay,delay.max(axis=1,keepdims=True),(delay>0).sum(axis=1,keepdims=True).astype(np.float32),util,ratio],axis=1).astype(np.float32)

def read(path):
    df=pd.read_csv(path)[FEATURES+[TARGET]]; x=df[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or (x[:,0]<=0).any() or not set(df[TARGET].unique())<={0,1} or df[TARGET].nunique()!=2:raise ValueError(f'Invalid input data: {path}')
    return df

def main():
    Path('data').mkdir(exist_ok=True)
    train, fresh=train_test_split(read('data/processed/train.csv'),test_size=.2,stratify=read('data/processed/train.csv')[TARGET],random_state=42)
    ref, remainder=train_test_split(read('data/processed/test.csv'),test_size=.5,stratify=read('data/processed/test.csv')[TARGET],random_state=42)
    cur, fresh_test=train_test_split(remainder,test_size=.5,stratify=remainder[TARGET],random_state=43)
    # Controlled, explicitly artificial cohort shift: upweight delinquency and low credit limits; no labels altered.
    shifted=cur[(cur['PAY_0']>0)|(cur['LIMIT_BAL']<=60000)]
    fresh_shift=fresh[(fresh['PAY_0']>0)|(fresh['LIMIT_BAL']<=60000)]
    for name,df in [('train',train),('reference',ref),('current',shifted),('fresh_train',pd.concat([train,fresh_shift],ignore_index=True)),('fresh_test',fresh_test)]:
        df.to_csv(f'data/{name}.csv',index=False)
if __name__=='__main__':main()
