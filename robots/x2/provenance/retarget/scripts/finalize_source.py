from pathlib import Path
import time,hashlib,json,os
from datetime import datetime,timezone
P=Path(__file__).resolve().parents[1];raw=P/'data/raw/seed';status=P/'records/source_download.json'
while Path('/proc/2035').exists():time.sleep(5)
f=raw/'soma_uniform.tar.gz'
if not f.exists():
 candidates=[x for x in raw.iterdir() if x.is_file() and x.stat().st_size==45188088297 and not x.with_name(x.name+'.aria2').exists()]
 assert len(candidates)==1,[x.name for x in candidates]
 candidates[0].rename(f)
h=hashlib.sha256()
with f.open('rb') as src:
 for b in iter(lambda:src.read(8*1024**2),b''):h.update(b)
assert h.hexdigest()=='0c1fd91628d2644d0d7c0b735ae64faa5fa79834280bc1ce7860a871e55f912c'
d={'status':'verified','repository':'bones-studio/seed','revision':'2f59b2077b9da34dd4e43618e705c7cb962c9a66','bytes':f.stat().st_size,'sha256':h.hexdigest(),'finished_utc':datetime.now(timezone.utc).isoformat(),'remote_only':True}
status.write_text(json.dumps(d,indent=2));print('FULL_SOURCE_VERIFIED',flush=True)
