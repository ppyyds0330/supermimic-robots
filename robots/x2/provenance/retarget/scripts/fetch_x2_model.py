from pathlib import Path
import requests,json,hashlib,concurrent.futures
P=Path(__file__).resolve().parents[1];rev='575cc6b988f976c23550e0db85aa1e5475d3652d'
r=requests.get('https://api.github.com/repos/AgibotTech/agibot_x2_urdf/git/trees/'+rev+'?recursive=1',timeout=60);r.raise_for_status()
files=[x for x in r.json()['tree'] if x['type']=='blob' and x['path'].startswith('X2_URDF-v1.3.0/')]
def fetch(x):
 p=P/'assets'/x['path'];p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() or hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest()!=x['sha']:
  q=requests.get('https://raw.githubusercontent.com/AgibotTech/agibot_x2_urdf/'+rev+'/'+x['path'],timeout=120);q.raise_for_status();p.write_bytes(q.content)
 b=p.read_bytes();assert len(b)==x['size']
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha']
 return {'path':str(p.relative_to(P)),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
rows=list(concurrent.futures.ThreadPoolExecutor(6).map(fetch,files))
(P/'records/x2_model_source.json').write_text(json.dumps({'status':'verified','repository':'AgibotTech/agibot_x2_urdf','revision':rev,'variant':'X2 Ultra v1.3.0','files':rows},indent=2))
print('X2_MODEL_VERIFIED',len(rows))
