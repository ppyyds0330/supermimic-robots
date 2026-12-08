from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET,copy
import warp as wp,newton
from soma_retargeter.robotics import robot_registry
from soma_retargeter.utils import newton_utils
P=Path(__file__).resolve().parents[1]
source=P/'assets/X2_URDF-v1.3.0/x2_ultra.urdf'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='f628a969aaf3d5785b8c8901611a85f358d7eb62a8b06b1216dc42291a72944e'
assert json.loads((P/'records/x2_model_source.json').read_text())['revision']=='575cc6b988f976c23550e0db85aa1e5475d3652d'
root=ET.parse(source).getroot();out=P/'assets/robotics/x2_ultra_v13';(out/'desc').mkdir(parents=True,exist_ok=True)
head=['head_yaw_joint','head_pitch_joint'];limits={}
for j in root.findall('joint'):
 if j.get('name') in head:
  j.set('type','fixed')
  for tag in ['axis','limit','dynamics']:
   el=j.find(tag)
   if el is not None:j.remove(el)
 elif j.get('type') in ['revolute','continuous']:
  limits[j.get('name')]={k:float(v) for k,v in j.find('limit').attrib.items()}
for mesh in root.iter('mesh'):
 f=source.parent/'meshes'/Path(mesh.get('filename')).name
 assert f.exists(),f
 mesh.set('filename',str(f))
assert len(limits)==29
urdf=out/'desc/x2_ultra_v13_29.urdf';ET.ElementTree(root).write(urdf,encoding='utf-8',xml_declaration=True)
# Determine the exact Newton coordinate order with mesh-free probe copies.
def names_for(path,label):
 r=ET.parse(path).getroot()
 for link in r.findall('link'):
  for tag in ['visual','collision']:
   for x in link.findall(tag):link.remove(x)
 f=P/'records'/f'probe_{label}.urdf';ET.ElementTree(r).write(f)
 b=newton.ModelBuilder();b.add_urdf(str(f),floating=True)
 return newton_utils.get_filtered_joint_names(b,[newton.JointType.REVOLUTE])
wp.init();wp.set_device('cuda:0')
original_names=names_for(P/'records/nvidia_x2_default.urdf','nvidia')
new_names=names_for(urdf,'x2')
builtin=P/'vendor/soma-retargeter/soma_retargeter/assets/robotics/agibot/x2/configs'
sc=json.loads((builtin/'soma_to_agibot_x2ultra_scaler_config.json').read_text())
assert len(sc['reference_joint_q'])==7+len(original_names)
byname=dict(zip(original_names,sc['reference_joint_q'][7:]));assert set(new_names)==set(limits)
sc['reference_joint_q']=sc['reference_joint_q'][:7]+[byname[n] for n in new_names]
sc['robot_type']='x2_ultra_v13';sc['human_joint_offsets'].pop('Head',None)
(out/'configs/soma_to_agibot_x2ultra_scaler_config.json').write_text(json.dumps(sc,indent=2))
cfg=json.loads((builtin/'soma_to_agibot_x2ultra_retargeter_config.json').read_text());cfg['ik_match_table'].pop('Head',None)
(out/'configs/soma_to_agibot_x2ultra_retargeter_config.json').write_text(json.dumps(cfg,indent=2))
(out/'configs/agibot_x2ultra_post_processing_config.json').write_bytes((builtin/'agibot_x2ultra_post_processing_config.json').read_bytes())
profile={'source_variant':'X2 Ultra v1.3.0','source_revision':'575cc6b988f976c23550e0db85aa1e5475d3652d','source_urdf_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'retarget_urdf_sha256':hashlib.sha256(urdf.read_bytes()).hexdigest(),'body_dofs':29,'head_fixed':head,'joints':limits,'newton_order':new_names,'reference_coordinates':len(sc['reference_joint_q']),'modifications':['fixed head at zero','absolute mesh paths','removed head IK task and offsets','mapped reference pose by joint name']}
(P/'configs/x2_model_profile.json').write_text(json.dumps(profile,indent=2));print('X2_CONFIGURED',len(new_names),len(sc['reference_joint_q']),flush=True)
