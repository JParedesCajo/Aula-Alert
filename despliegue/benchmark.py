import argparse,time,json,csv
from pathlib import Path
import requests,numpy as np
p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--n',type=int,default=100);a=p.parse_args()
image=Path(a.image).read_bytes(); rows=[]
with requests.Session() as s:
    for i in range(a.n):
        start=time.perf_counter(); r=s.post('http://localhost:8010/predict',files={'file':('frame.jpg',image,'image/jpeg')},timeout=60);r.raise_for_status();j=r.json();rows.append({'request':i+1,'e2e_ms':(time.perf_counter()-start)*1000,'service_ms':j['inference_ms'],'count':len(j['detections'])})
        if (i+1)%10==0:print(i+1,flush=True)
out=Path('figures/api_benchmark');out.mkdir(parents=True,exist_ok=True)
with (out/'requests.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
v=[r['e2e_ms'] for r in rows]; result={'requests':len(v),'p50_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95)),'mean_ms':float(np.mean(v))}
(out/'summary.json').write_text(json.dumps(result,indent=2));print(result)
