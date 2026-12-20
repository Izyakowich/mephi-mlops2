import hashlib, hmac, json, os, time, logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field, FiniteFloat
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

logging.basicConfig(level=logging.INFO,format='%(message)s'); logger=logging.getLogger('scoring')
REQUESTS=Counter('scoring_requests_total','Requests',['variant','status'])
LATENCY=Histogram('scoring_inference_seconds','Inference latency',['variant'],buckets=(.001,.005,.01,.025,.05,.1,.25,.5,1))
SCORES=Histogram('scoring_probability','Probability distribution',['variant'],buckets=(.1,.2,.3,.4,.5,.6,.7,.8,.9,1))
READY=Gauge('scoring_ready','Model availability')
models={}
@asynccontextmanager
async def lifespan(app):
    root=Path(os.environ.get('MODEL_ROOT','models')); opts=ort.SessionOptions(); opts.intra_op_num_threads=int(os.getenv('ORT_THREADS','1')); opts.inter_op_num_threads=1
    provider=os.getenv('ORT_PROVIDER','CPUExecutionProvider'); filename=os.getenv('MODEL_FILE','model.int8.onnx')
    if provider not in ort.get_available_providers(): raise RuntimeError(f'{provider} unavailable')
    for v in ('a','b'):
        f=root/v; path=f/filename; meta=json.loads((f/'metadata.json').read_text()); sess=ort.InferenceSession(str(path),sess_options=opts,providers=[provider])
        if provider not in sess.get_providers(): raise RuntimeError(f'Failed to initialize {provider}')
        version=hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if filename=='model.int8.onnx' and version!=meta['version']:raise RuntimeError('Model checksum mismatch')
        models[v]=(sess,version,meta['features'])
    READY.set(1); yield; READY.set(0); models.clear()
app=FastAPI(title='Учебный кредитный скоринг',lifespan=lifespan)
class Request(BaseModel):
    experiment_id: Annotated[str|None, Field(default=None,min_length=1,max_length=128)] = None
    LIMIT_BAL: Annotated[FiniteFloat,Field(gt=0,le=1e9)]
    SEX: int|None = None
    EDUCATION: int|None = None
    MARRIAGE: int|None = None
    AGE: int|None = None
    PAY_0: Annotated[int,Field(ge=-2,le=8)]
    PAY_2: Annotated[int,Field(ge=-2,le=8)]
    PAY_3: Annotated[int,Field(ge=-2,le=8)]
    PAY_4: Annotated[int,Field(ge=-2,le=8)]
    PAY_5: Annotated[int,Field(ge=-2,le=8)]
    PAY_6: Annotated[int,Field(ge=-2,le=8)]
    BILL_AMT1: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    BILL_AMT2: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    BILL_AMT3: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    BILL_AMT4: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    BILL_AMT5: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    BILL_AMT6: Annotated[FiniteFloat,Field(ge=-1e9,le=1e9)]
    PAY_AMT1: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
    PAY_AMT2: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
    PAY_AMT3: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
    PAY_AMT4: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
    PAY_AMT5: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
    PAY_AMT6: Annotated[FiniteFloat,Field(ge=0,le=1e9)]
@app.get('/health/live')
def live():return {'status':'ok'}
@app.get('/health')
@app.get('/health/ready')
def ready():
    if len(models)!=2:raise HTTPException(503,'not ready')
    return {'status':'ready','versions':{v:m[1] for v,m in models.items()}}
@app.get('/metrics',include_in_schema=False)
def metrics():return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
def variant(key,percent):return 'b' if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%100<percent else 'a'
@app.post('/predict')
def score(body:Request,x_api_key:Annotated[str|None,Header()]=None):
    secret=os.getenv('SCORING_API_KEY','')
    if not secret or not hmac.compare_digest(x_api_key or '',secret):raise HTTPException(401,'invalid API key')
    v=variant(body.experiment_id,int(os.getenv('AB_PERCENT','10'))) if body.experiment_id else 'a'; start=time.perf_counter()
    try:
        sess,version,features=models[v]; payload=body.model_dump(); p=float(sess.run(['probability'],{'features':np.asarray([[payload[f] for f in features]],np.float32)})[0][0,0]); SCORES.labels(v).observe(p); REQUESTS.labels(v,'200').inc()
        logger.info(json.dumps({'event':'prediction','variant':v,'version':version,'status':200,'duration_ms':round((time.perf_counter()-start)*1000,3)})); return {'default_probability':p,'default_prediction':int(p>=.5),'probability':p,'variant':v,'model_version':version,'educational_only':True}
    except Exception:
        REQUESTS.labels(v,'500').inc(); logger.error(json.dumps({'event':'prediction','variant':v,'status':500}));raise HTTPException(500,'inference failed')
    finally:LATENCY.labels(v).observe(time.perf_counter()-start)
