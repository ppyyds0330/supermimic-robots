from pathlib import Path
import requests,json,hashlib
P=Path(__file__).resolve().parents[1];rev='2f59b2077b9da34dd4e43618e705c7cb962c9a66';token=(Path.home()/'.cache/huggingface/token').read_text().strip();s=requests.Session();s.headers['Authorization']='Bearer '+token
out=P/'data/raw/seed';rows=[]
for name in ['README.md','LICENSE.md']:
 r=s.get('https://hf-mirror.com/datasets/bones-studio/seed/resolve/'+rev+'/'+name,timeout=60);r.raise_for_status();(out/name).write_bytes(r.content);rows.append({'path':name,'bytes':len(r.content),'sha256':hashlib.sha256(r.content).hexdigest()})
r=s.get('https://hf-mirror.com/api/datasets/bones-studio/seed/tree/'+rev+'/metadata',params={'recursive':'true','limit':1000},timeout=60);r.raise_for_status();files=[x for x in r.json() if x['type']=='file'];(P/'records/seed_metadata_catalog.json').write_text(json.dumps(files,indent=2));(P/'records/seed_legal_metadata.json').write_text(json.dumps(rows,indent=2));print('SEED_METADATA_FILES',[(x['path'],x['size']) for x in files],flush=True)
