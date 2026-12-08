from pathlib import Path
import xml.etree.ElementTree as ET,json
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from x2_data_contract import P,JOINTS,KinematicQC
src=P/'assets/X2_URDF-v1.3.0/x2_ultra.xml';r=ET.parse(src).getroot();r.find('compiler').set('meshdir',str(src.parent/'meshes'));heads={'head_yaw_joint','head_pitch_joint'}
for parent in r.iter():
 for el in list(parent):
  if (el.tag=='joint' and el.get('name') in heads) or el.get('joint') in heads:parent.remove(el)
world=r.find('worldbody');ET.SubElement(world,'geom',name='preview_ground',type='plane',size='200 200 .1',rgba='.22 .25 .3 1');ET.SubElement(world,'light',pos='0 -3 5',dir='0 0 -1',diffuse='.8 .8 .8')
scene=P/'assets/x2_ultra_v13_29_scene.xml';ET.ElementTree(r).write(scene,encoding='utf-8',xml_declaration=True)
model=mujoco.MjModel.from_xml_path(str(scene));state=mujoco.MjData(model);assert model.nq==36 and model.nv==35
qc=KinematicQC();rng=np.random.default_rng(42);n=32;angles=rng.uniform(qc.lower*.6,qc.upper*.6,size=(n,29));rootpos=np.column_stack([rng.normal(size=(n,2)),np.ones(n)*.7]);q=Rotation.from_rotvec(rng.normal(size=(n,3))*.3).as_quat();rr=Rotation.from_quat(q).as_matrix();poses={'base_link':(rr,rootpos)}
for parent,child,name,xyz,origin,axis in qc.tree:
 pr,pt=poses[parent];cr=pr@origin;ct=pt+np.einsum('nij,j->ni',pr,xyz)
 if name in JOINTS:cr=cr@Rotation.from_rotvec(angles[:,JOINTS.index(name),None]*axis).as_matrix()
 poses[child]=(cr,ct)
names=['pelvis','torso_link','left_ankle_roll_link','right_ankle_roll_link','left_elbow_link','right_elbow_link'];max_pos=max_rot=0.
for i in range(n):
 state.qpos[:3]=rootpos[i];state.qpos[3:7]=q[i,[3,0,1,2]]
 for j,name in enumerate(JOINTS):state.qpos[int(model.joint(name).qposadr[0])]=angles[i,j]
 mujoco.mj_kinematics(model,state)
 for name in names:
  bid=model.body(name).id;expected_r,expected_t=poses[name];max_pos=max(max_pos,float(np.max(np.abs(state.xpos[bid]-expected_t[i]))));max_rot=max(max_rot,float(np.max(np.abs(state.xmat[bid].reshape(3,3)-expected_r[i]))))
assert max_pos<1e-5,(max_pos,max_rot);assert max_rot<1e-5
report={'status':'passed','poses':n,'body_links':names,'max_position_difference_m':max_pos,'max_rotation_matrix_difference':max_rot,'mujoco_version':mujoco.__version__,'nq':model.nq,'nv':model.nv,'scene':str(scene)};(P/'records/fk_validation.json').write_text(json.dumps(report,indent=2));print('X2_FK_MUJOCO_VERIFIED',report,flush=True)
