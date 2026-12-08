"""Cloud-only motion contract: metres, radians, 50 Hz, world-frame velocities."""
from pathlib import Path
import json,struct,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import ConvexHull
P=Path(__file__).resolve().parents[1]
JOINTS=[f'{s}_{j}_joint' for s in ['left','right'] for j in ['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll']]+[f'waist_{j}_joint' for j in ['yaw','pitch','roll']]+[f'{s}_{j}_joint' for s in ['left','right'] for j in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_yaw','wrist_pitch','wrist_roll']]
FIELDS={'root_pos_w':3,'root_quat_w':4,'root_lin_vel_w':3,'root_ang_vel_w':3,'joint_pos':29,'joint_vel':29}
FPS=50.0

def convert(raw,source_fps,newton_names):
 raw=np.asarray(raw,dtype=np.float64)
 if raw.ndim!=2 or raw.shape[1]!=36 or len(raw)<2:raise ValueError(f'bad raw shape {raw.shape}')
 if not np.isfinite(raw).all() or source_fps<=0:raise ValueError('invalid raw data')
 assert set(newton_names)==set(JOINTS)
 t=np.arange(len(raw),dtype=float)/source_fps;u=np.arange(int(np.floor(t[-1]*FPS+1e-7))+1)/FPS
 if len(u)<2:raise ValueError('too_short')
 xyz=np.column_stack([np.interp(u,t,raw[:,j]) for j in range(3)]);origin=xyz[0,:2].copy();xyz[:,:2]-=origin
 rot=Slerp(t,Rotation.from_quat(raw[:,3:7]))(u);q=rot.as_quat()
 signs=np.ones(len(q));signs[1:]=np.cumprod(np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1,1));q*=signs[:,None]
 joints=np.column_stack([np.interp(u,t,raw[:,7+newton_names.index(n)]) for n in JOINTS])
 edge=2 if len(u)>2 else 1;qd=np.gradient(joints,1/FPS,axis=0,edge_order=edge);v=np.gradient(xyz,1/FPS,axis=0,edge_order=edge)
 omega=(rot[1:]*rot[:-1].inv()).as_rotvec()*FPS;w=np.empty((len(u),3));w[0]=omega[0];w[-1]=omega[-1]
 if len(u)>2:w[1:-1]=(omega[:-1]+omega[1:])/2
 arrays=dict(zip(FIELDS,[xyz,q[:,[3,0,1,2]],v,w,joints,qd]));arrays={k:np.asarray(x,dtype='<f4') for k,x in arrays.items()}
 return arrays,{'source_frames':len(raw),'source_fps':float(source_fps),'frames':len(u),'removed_xy_origin_m':origin.tolist()}

class KinematicQC:
 def __init__(self):
  profile=json.loads((P/'configs/x2_model_profile.json').read_text());lim=profile['joints'];self.lower=np.array([lim[n]['lower'] for n in JOINTS]);self.upper=np.array([lim[n]['upper'] for n in JOINTS]);self.speed=np.array([lim[n]['velocity'] for n in JOINTS]);self.tree=[]
  r=ET.parse(P/'assets/robotics/x2_ultra_v13/desc/x2_ultra_v13_29.urdf').getroot();remaining=list(r.findall('joint'));done={'base_link'}
  while remaining:
   progressed=False
   for j in remaining[:]:
    parent=j.find('parent').get('link');child=j.find('child').get('link')
    if parent not in done:continue
    origin=j.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ');axis=j.find('axis');axis=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.zeros(3)
    self.tree.append((parent,child,j.get('name'),xyz,Rotation.from_euler('xyz',rpy).as_matrix(),axis));done.add(child);remaining.remove(j);progressed=True
   if not progressed:raise ValueError('disconnected URDF')
  self.feet={}
  for side in ['left','right']:
   link=f'{side}_ankle_roll_link';el=next(x for x in r.findall('link') if x.get('name')==link);mesh=el.find('collision/geometry/mesh')
   body=Path(mesh.get('filename')).read_bytes();count=int.from_bytes(body[80:84],'little');assert len(body)==84+50*count
   dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]);v=np.frombuffer(body[84:],dtype=dtype)['v'].reshape(-1,3).astype(float);v=np.unique(v,axis=0);v=v[ConvexHull(v).vertices]
   org=el.find('collision/origin')
   if org is not None:v=v@Rotation.from_euler('xyz',np.fromstring(org.get('rpy','0 0 0'),sep=' ')).as_matrix().T+np.fromstring(org.get('xyz','0 0 0'),sep=' ')
   self.feet[link]=v
 def evaluate(self,a):
  rr=Rotation.from_quat(a['root_quat_w'][:,[1,2,3,0]]).as_matrix();world={'base_link':(rr,a['root_pos_w'].astype(float))};body_min=a['root_pos_w'][:,2].astype(float).copy();footz=[]
  for parent,child,name,xyz,origin,axis in self.tree:
   pr,pt=world[parent];cr=pr@origin;ct=pt+np.einsum('nij,j->ni',pr,xyz)
   if name in JOINTS:cr=cr@Rotation.from_rotvec(a['joint_pos'][:,JOINTS.index(name),None]*axis).as_matrix()
   world[child]=(cr,ct);body_min=np.minimum(body_min,ct[:,2])
   if child in self.feet:footz.append((cr[:,2,:]@self.feet[child].T+ct[:,2,None]).min(axis=1))
  fz=np.min(np.stack(footz),axis=0);qerr=float(np.abs(np.linalg.norm(a['root_quat_w'],axis=1)-1).max());violation=float(max((self.lower-a['joint_pos']).max(),(a['joint_pos']-self.upper).max(),0));velratio=float((np.abs(a['joint_vel'])/self.speed).max());reasons=[]
  if not all(np.isfinite(v).all() for v in a.values()):reasons.append('nonfinite')
  if qerr>1e-4:reasons.append('quaternion_norm')
  if violation>1e-4:reasons.append('joint_position_limit')
  if velratio>1.001:reasons.append('joint_velocity_limit')
  if fz.min() < -.06 or (fz<-.02).mean()>.05:reasons.append('foot_penetration')
  metrics={'quaternion_norm_error':qerr,'joint_position_violation_rad':violation,'joint_speed_peak_ratio':velratio,'foot_min_z_m':float(fz.min()),'foot_penetration_fraction':float((fz<-.02).mean()),'body_origin_min_z_m':float(body_min.min()),'root_height_min_m':float(a['root_pos_w'][:,2].min()),'root_height_max_m':float(a['root_pos_w'][:,2].max())}
  return reasons,metrics

def write_header(f,rows,cols):
 desc=repr({'descr':'<f4','fortran_order':False,'shape':(int(rows),int(cols))}).encode('ascii');assert len(desc)<4083
 f.seek(0);f.write(b'\x93NUMPY\x02\x00'+struct.pack('<I',4084)+desc.ljust(4083,b' ')+b'\n')

class PackedWriter:
 def __init__(self,path,resume=False):
  self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.state_path=self.path/'progress.json';self.manifest=self.path/'motions.jsonl';self.rows=[];self.frames=0;self.files={}
  if resume and self.state_path.exists():
   st=json.loads(self.state_path.read_text());self.frames=st['frames']
   with self.manifest.open('r+b') as f:f.truncate(st['manifest_bytes'])
   self.rows=[json.loads(x) for x in self.manifest.read_text().splitlines()]
  elif self.manifest.exists():raise ValueError('existing output requires --resume')
  for k,cols in FIELDS.items():
   f=(self.path/(k+'.npy')).open('r+b' if resume and (self.path/(k+'.npy')).exists() else 'w+b');write_header(f,self.frames,cols);f.truncate(4096+self.frames*cols*4);f.seek(0,2);self.files[k]=f
  (self.path/'joint_names.json').write_text(json.dumps(JOINTS,indent=2));np.save(self.path/'fps.npy',np.array(FPS,dtype=np.float32))
 def commit(self,items):
  import os
  for a,row in items:
   row=dict(row)
   if a is not None:
    n=len(a['joint_pos']);row.update(start=self.frames,end=self.frames+n);self.frames+=n
    for k in FIELDS:self.files[k].write(a[k].tobytes(order='C'))
   self.rows.append(row)
  for k,f in self.files.items():
   write_header(f,self.frames,FIELDS[k]);f.flush();os.fsync(f.fileno());f.seek(0,2)
  with self.manifest.open('a') as m:
   for row in self.rows[-len(items):]:m.write(json.dumps(row,separators=(',',':'))+'\n')
   m.flush();os.fsync(m.fileno());size=m.tell()
  st={'frames':self.frames,'seen':len(self.rows),'retargeted':sum(x.get('status')=='retargeted' for x in self.rows),'manifest_bytes':size};tmp=self.state_path.with_suffix('.tmp');tmp.write_text(json.dumps(st,indent=2));tmp.replace(self.state_path)
 def finish(self):
  for f in self.files.values():f.close()
  rows=[x for x in self.rows if x.get('status')=='retargeted'];np.save(self.path/'motion_ends.npy',np.array([x['end'] for x in rows],dtype=np.int64));(self.path/'motion_names.json').write_text(json.dumps([x['source'] for x in rows]));np.save(self.path/'training_candidate_indices.npy',np.array([i for i,x in enumerate(rows) if not x['qc_flags']],dtype=np.int64))
