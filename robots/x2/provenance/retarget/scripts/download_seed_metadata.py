from pathlib import Path
import requests,json,hashlib,concurrent.futures
P=Path(__file__).resolve().parents[1];rev='2f59b2077b9da34dd4e43618e705c7cb962c9a66';token=(Path.home()/'.cache/huggingface/token').read_text().strip();files=json.loads((P/'records/seed_metadata_catalog.json').read_text())
def fetch(x):
 p=P/'data/raw/seed'/x['path'];p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.part');h=hashlib.sha256()
 with requests.get('https://hf-mirror.com/datasets/bones-studio/seed/resolve/'+rev+'/'+x['path'],headers={'Authorization':'Bearer '+token},stream=True,timeout=90) as r:
  r.raise_for_status()
  with tmp.open('wb') as f:
   for b in r.iter_content(4*1024**2):f.write(b);h.update(b)
 assert tmp.stat().st_size==x['size']
 if x.get('lfs'):assert h.hexdigest()==x['lfs']['oid']
 tmp.replace(p);return {'path':x['path'],'bytes':x['size'],'sha256':h.hexdigest()}
rows=list(concurrent.futures.ThreadPoolExecutor(3).map(fetch,files));(P/'records/seed_metadata_verified.json').write_text(json.dumps(rows,indent=2));print('SEED_METADATA_VERIFIED',len(rows),flush=True)
