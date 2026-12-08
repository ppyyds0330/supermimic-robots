"""Paper Appendix E filtering, with X2 geometry and explicit X2 standing band."""
import os
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path, PurePosixPath
import csv,json,time,multiprocessing as mp
from collections import Counter
import numpy as np
import mujoco
P=Path(__file__).resolve().parents[1]
SRC=Path(os.environ.get('X2_RAW_DATA_DIR',str(P/'data/packed/x2_bones_all_50hz')))
OUT=P/'data/packed/x2_bones_paper_50hz'
FIELDS=['root_pos_w','root_quat_w','root_lin_vel_w','root_ang_vel_w','joint_pos','joint_vel']
STATE={}
def runlen(mask):
 a=np.diff(np.r_[False,mask,False].astype(np.int8));s=np.flatnonzero(a==1);e=np.flatnonzero(a==-1)
 return int((e-s).max(initial=0))
def init():
 arrays={k:np.load(SRC/(k+'.npy'),mmap_mode='r') for k in FIELDS}
 ends=np.load(SRC/'motion_ends.npy'); names=json.loads((SRC/'motion_names.json').read_text())
 tree=__import__('xml.etree.ElementTree',fromlist=['ElementTree']).parse(P/'assets/x2_ultra/x2_29dof.xml')
 tree.getroot().find('compiler').set('meshdir',str(P/'assets/x2_ultra/meshes'))
 model=mujoco.MjModel.from_xml_string(__import__('xml.etree.ElementTree',fromlist=['ElementTree']).tostring(tree.getroot(),encoding='unicode'))
 feet=np.array([i for i in range(model.ngeom) if '_foot_' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '') and (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '').endswith('_collision')])
 assert len(feet)==24 and (model.geom_type[feet]==mujoco.mjtGeom.mjGEOM_SPHERE).all()
 assert model.nq==36
 STATE.update(arrays=arrays,ends=ends,names=names,model=model,data=mujoco.MjData(model),feet=feet)
def check(i):
 s=STATE;start=0 if i==0 else int(s['ends'][i-1]);end=int(s['ends'][i]);a=s['arrays'];n=end-start
 q=a['root_quat_w'][start:end];z=a['root_pos_w'][start:end,2]
 gate=(1-2*(q[:,1]**2+q[:,2]**2)>.8)&(z>.45)&(z<.85)
 gate&=(np.linalg.norm(a['root_lin_vel_w'][start:end],axis=1)<.15)&(np.sqrt((a['joint_vel'][start:end]**2).mean(axis=1))<.5)
 zmin=np.empty(n);floating=np.zeros(n,dtype=bool);d=s['data'];m=s['model'];feet=s['feet']
 for j,f in enumerate(range(start,end)):
  d.qpos[:3]=a['root_pos_w'][f];d.qpos[3:7]=a['root_quat_w'][f];d.qpos[7:]=a['joint_pos'][f]
  mujoco.mj_kinematics(m,d);zmin[j]=d.xpos[1:,2].min()
  if gate[j]: floating[j]=np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])>.02
 reason=''
 if runlen(zmin>.2)>=30:reason='elevated_support'
 elif (zmin<-.12).any() or (zmin<-.08).mean()>.8:reason='ground_penetration'
 elif runlen(floating)>=25:reason='floating_feet'
 return i,reason,{'body_min_z':float(zmin.min()),'elevated_frames_run':runlen(zmin>.2),'floating_frames_run':runlen(floating)}
def main():
 t=time.monotonic();names=json.loads((SRC/'motion_names.json').read_text());ends=np.load(SRC/'motion_ends.npy');lens=np.diff(ends,prepend=0)
 reference={}
 with (P/'local_artifacts/records/g1_filter_reference.csv').open() as f:
  for row in csv.DictReader(f):
   key=tuple(PurePosixPath(row['source']).parts[-2:]);reference[key]=row['reason'] if row['reason'].startswith('name:') else ''
 reasons={};todo=[]
 for i,n in enumerate(names):
  path=PurePosixPath(n);key=(path.parent.name,path.stem)
  if key not in reference:raise ValueError(('Missing semantic filter reference',n))
  if reference[key]: reasons[i]=(reference[key],{})
  else:todo.append(i)
 print('NAME_FILTER',len(names),len(todo),flush=True)
 with mp.get_context('fork').Pool(18,initializer=init) as pool:
  for k,(i,r,metrics) in enumerate(pool.imap_unordered(check,todo,chunksize=32),1):
   reasons[i]=(r,metrics)
   if k%2000==0:print('FILTER_PROGRESS',k,len(todo),round(time.monotonic()-t),flush=True)
 keep=[i for i in range(len(names)) if not reasons[i][0]]
 OUT.mkdir(parents=True,exist_ok=False)
 with (OUT/'filter_manifest.jsonl').open('w') as f:
  for i,n in enumerate(names):f.write(json.dumps(dict(index=i,source=n,frames=int(lens[i]),keep=not bool(reasons[i][0]),reason=reasons[i][0],metrics=reasons[i][1]))+'\n')
 newends=np.cumsum(lens[keep]);total=int(newends[-1])
 for key in FIELDS:
  src=np.load(SRC/(key+'.npy'),mmap_mode='r');dst=np.lib.format.open_memmap(OUT/(key+'.npy'),mode='w+',dtype=np.float32,shape=(total,src.shape[1]));offset=0
  for i in keep:
   lo=0 if i==0 else int(ends[i-1]);hi=int(ends[i]);dst[offset:offset+hi-lo]=src[lo:hi];offset+=hi-lo
  dst.flush();del dst
  print('PACKED',key,total,flush=True)
 np.save(OUT/'motion_ends.npy',newends);np.save(OUT/'fps.npy',np.array(50.));np.save(OUT/'selected_source_indices.npy',np.array(keep,dtype=np.int64))
 (OUT/'motion_names.json').write_text(json.dumps([names[i] for i in keep]));(OUT/'joint_names.json').write_bytes((SRC/'joint_names.json').read_bytes())
 report=dict(raw_clips=len(names),after_name_filter=len(todo),clips=len(keep),total_frames=total,hours=total/50/3600,counts=dict(Counter(x[0] or 'kept' for x in reasons.values())),elapsed_seconds=time.monotonic()-t,source=str(SRC),output=str(OUT),paper_exact_dataset=False,x2_standing_height_band=[.45,.85],upright_z=.8,still_root_speed=.15,still_joint_rms=.5,name_filter_reference='Previously retained public reproduction-derived G1 semantic exclusions mapped by date and clip stem; G1 feasibility exclusions are NOT reused.')
 (OUT/'manifest_summary.json').write_text(json.dumps(report,indent=2));print('FILTER_DONE',json.dumps(report),flush=True)
if __name__=='__main__':main()
