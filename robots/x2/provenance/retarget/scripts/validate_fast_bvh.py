from pathlib import Path
import json,time,contextlib,io
import numpy as np,warp as wp
from soma_retargeter.io import bvh
from fast_bvh import FastBVHLoader
from x2_data_contract import P
wp.init();wp.set_device('cuda:0');loader=FastBVHLoader();rows=[]
files=list((P/'data/source_probe').glob('*.bvh'))+list((P/'vendor/soma-retargeter/assets/motions/bvh').glob('*.bvh'))
for f in files:
 with contextlib.redirect_stdout(io.StringIO()):
  t=time.time();s,a=bvh.load_bvh(f);original_s=time.time()-t;t=time.time();ss,b=loader.load(f);fast_s=time.time()-t
 assert s.joint_names==ss.joint_names;assert a.num_frames==b.num_frames;assert a.sample_rate==b.sample_rate
 delta=float(np.max(np.abs(a.local_transforms-b.local_transforms)));assert delta<1e-7,(f.name,delta)
 rows.append({'name':f.name,'frames':a.num_frames,'max_transform_error':delta,'original_seconds':original_s,'fast_seconds':fast_s})
(P/'records/fast_bvh_validation.json').write_text(json.dumps({'status':'passed','motions':len(rows),'rows':rows},indent=2));print('FAST_BVH_VERIFIED',len(rows),'max_error',max(r['max_transform_error'] for r in rows),'seconds',sum(r['original_seconds'] for r in rows),sum(r['fast_seconds'] for r in rows),flush=True)
