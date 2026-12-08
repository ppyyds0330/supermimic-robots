from pathlib import Path
import requests,hashlib,json,concurrent.futures
P=Path(__file__).resolve().parents[1];v=P/'vendor/soma-retargeter';rev='cbdb2b494a2af82137bf9b6f15122d60167281c4'
def fetch(f):
 pointer=f.read_text();expected=pointer.split('oid sha256:')[1].splitlines()[0];size=int(pointer.split('size ')[1].splitlines()[0]);r=requests.get('https://media.githubusercontent.com/media/NVIDIA/soma-retargeter/'+rev+'/'+str(f.relative_to(v)),timeout=90);r.raise_for_status();assert len(r.content)==size;assert hashlib.sha256(r.content).hexdigest()==expected;f.write_bytes(r.content);return {'path':str(f.relative_to(v)),'bytes':size,'sha256':expected}
files=[f for f in (v/'soma_retargeter/assets/soma').rglob('*') if f.is_file() and f.read_bytes().startswith(b'version https://git-lfs')]
rows=list(concurrent.futures.ThreadPoolExecutor(2).map(fetch,files));(P/'records/soma_helper_inputs.json').write_text(json.dumps(rows,indent=2));print('SOMA_HELPERS_VERIFIED',len(rows),flush=True)
