from pathlib import Path
import requests,subprocess,shutil,json,hashlib,time
from datetime import datetime,timezone
P=Path(__file__).resolve().parents[1]
OUT=P/'data/raw/seed';OUT.mkdir(parents=True,exist_ok=True)
expected='0c1fd91628d2644d0d7c0b735ae64faa5fa79834280bc1ce7860a871e55f912c'
size=45188088297
status=P/'records/source_download.json'
def save(a):
 t=status.with_suffix('.tmp');t.write_text(json.dumps(a,indent=2));t.replace(status)
try:
 token=(Path.home()/'.cache/huggingface/token').read_text().strip()
 url='https://hf-mirror.com/datasets/bones-studio/seed/resolve/2f59b2077b9da34dd4e43618e705c7cb962c9a66/soma_uniform.tar.gz'
 r=requests.head(url,headers={'Authorization':'Bearer '+token},allow_redirects=True,timeout=60);r.raise_for_status()
 aria=shutil.which('aria2c')
 if not aria:raise RuntimeError('aria2c is not installed')
 save({'status':'downloading','pid':__import__('os').getpid(),'bytes_expected':size,'sha256_expected':expected,'repository':'bones-studio/seed','revision':'2f59b2077b9da34dd4e43618e705c7cb962c9a66','remote_only':True})
 cmd=[aria,'--input-file=-','--dir='+str(OUT),'--out=soma_uniform.tar.gz','--continue=true','--allow-overwrite=true','--auto-file-renaming=false','--file-allocation=none','--max-connection-per-server=8','--split=8','--min-split-size=8M','--summary-interval=30','--max-tries=8','--retry-wait=10','--console-log-level=warn','--download-result=hide']
 with (P/'records/aria_download.log').open('w') as log:
  q=subprocess.run(cmd,input=r.url+'\n  out=soma_uniform.tar.gz\n',text=True,stdout=log,stderr=subprocess.STDOUT)
 if q.returncode:raise RuntimeError('aria2c exit '+str(q.returncode))
 f=OUT/'soma_uniform.tar.gz';assert f.stat().st_size==size
 save({'status':'hashing','bytes':size})
 h=hashlib.sha256()
 with f.open('rb') as src:
  for b in iter(lambda:src.read(8*1024**2),b''):h.update(b)
 assert h.hexdigest()==expected
 save({'status':'verified','bytes':size,'sha256':h.hexdigest(),'finished_utc':datetime.now(timezone.utc).isoformat(),'remote_only':True})
except BaseException as e:
 save({'status':'failed','error':type(e).__name__+':'+str(e)[:500]});raise
