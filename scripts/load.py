import argparse, concurrent.futures, json, os, time
from pathlib import Path
import httpx,numpy as np
p=argparse.ArgumentParser();p.add_argument('--url',default='http://localhost:8000/predict');p.add_argument('--workers',type=int,default=16);p.add_argument('--requests',type=int,default=1000);p.add_argument('--out',default='reports/load.json');a=p.parse_args()
base=json.loads(Path('client_example.json').read_text())
with httpx.Client(timeout=10,trust_env=False,headers={'X-API-Key':os.environ['SCORING_API_KEY']},limits=httpx.Limits(max_connections=a.workers)) as c:
    def request(i):
        start=time.perf_counter()
        try:r=c.post(a.url,json={**base,'experiment_id':str(i)});status=r.status_code
        except httpx.HTTPError: status=0
        return (time.perf_counter()-start)*1000,status
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool: results=list(pool.map(request,range(a.requests)))
    elapsed=time.perf_counter()-t
lat=[v for v,s in results if s==200]; report={'requests':a.requests,'concurrency':a.workers,'success':len(lat),'errors':a.requests-len(lat),'successful_rps':len(lat)/elapsed,'p95_ms':float(np.percentile(lat,95)) if lat else None,'p99_ms':float(np.percentile(lat,99)) if lat else None};Path(a.out).parent.mkdir(exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2));print(report)
