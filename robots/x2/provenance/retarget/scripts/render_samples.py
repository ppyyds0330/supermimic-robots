"""Render a cloud-only kinematic reference preview; this is not a policy rollout."""
import os
os.environ['MUJOCO_GL']='egl'
from pathlib import Path
import json,subprocess,shutil
import numpy as np,mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from x2_data_contract import P,JOINTS,FPS
from export_motion import export
D=Path(os.environ.get('X2_PREVIEW_DATA',str(P/'data/packed/x2_bones_all_50hz')));out=Path(os.environ.get('X2_PREVIEW_OUT',str(P/'data/samples')));out.mkdir(exist_ok=True)
rows=[json.loads(x) for x in (D/'motions.jsonl').read_text().splitlines()];chosen=[]
for word in ['walk','dance','wave','body_check']:
 possible=[i for i,r in enumerate(rows) if word in r['source'].lower() and 50<=r['frames']<=1500 and not r['qc_flags'] and i not in chosen]
 if not possible:possible=[i for i,r in enumerate(rows) if word in r['source'].lower() and 50<=r['frames']<=1500 and i not in chosen]
 if possible:chosen.append(possible[0])
assert chosen
ffmpeg=shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe();assert ffmpeg,'ffmpeg required for preview'
model=mujoco.MjModel.from_xml_path(str(P/'assets/x2_ultra_v13_29_scene.xml'));state=mujoco.MjData(model);model.vis.global_.offwidth=960;model.vis.global_.offheight=720;renderer=mujoco.Renderer(model,height=720,width=960);cam=mujoco.MjvCamera();cam.distance=2.6;cam.azimuth=135;cam.elevation=-15;video=out/'x2_bones_reference_preview.mp4';log=(P/'records/render_preview.log').open('w');proc=subprocess.Popen([ffmpeg,'-y','-loglevel','warning','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','30','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log);manifest=[];count=0
for index in chosen:
 a,name=export(index,out/(f'{index:06d}_'+Path(rows[index]['source']).stem+'.npz'),D);n=min(len(a['joint_pos']),500)
 for frame_index in np.round(np.arange(int(n/FPS*30))*FPS/30).astype(int):
  i=min(int(frame_index),n-1);state.qpos[:3]=a['root_pos_w'][i];state.qpos[3:7]=a['root_quat_w'][i]
  for j,joint in enumerate(JOINTS):state.qpos[int(model.joint(joint).qposadr[0])]=a['joint_pos'][i,j]
  mujoco.mj_forward(model,state);cam.lookat[:]=state.qpos[:3]+[0,0,-.05];renderer.update_scene(state,camera=cam);pixels=renderer.render();assert float(pixels.std())>10
  im=Image.fromarray(pixels);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,42),fill=(15,15,15));draw.text((12,7),'KINEMATIC REFERENCE / NOT RL POLICY   '+Path(name).stem,fill='white');proc.stdin.write(np.asarray(im).tobytes());count+=1
 manifest.append({'index':index,'source':name,'exported_frames':len(a['joint_pos']),'preview_frames_50hz':n,'qc_flags':rows[index]['qc_flags']})
proc.stdin.close();code=proc.wait();renderer.close();log.close();assert code==0 and video.stat().st_size>10000
(P/('records/preview_smoke.json' if os.environ.get('X2_PREVIEW_DATA') else 'records/sample_exports.json')).write_text(json.dumps({'status':'passed','video':str(video),'video_frames':count,'fps':30,'scope':'kinematic reference playback, no RL policy','samples':manifest},indent=2));print('CLOUD_PREVIEW_READY',count,flush=True)
