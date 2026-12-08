"""Stream SOMA BVH from a verified cloud tar into resumable X2 packed arrays."""
import os
os.environ.setdefault('TQDM_DISABLE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path,PurePosixPath
import argparse,json,tarfile,hashlib,time,traceback,contextlib,io,re,shutil,faulthandler,signal,queue,threading
from collections import Counter
import numpy as np
import warp as wp,newton
from soma_retargeter.io import bvh as bvh_utils
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics import robot_registry
from soma_retargeter.utils import newton_utils
from soma_retargeter.utils.space_conversion_utils import SpaceConverter,get_facing_direction_type_from_str
from batched_recording import install as install_batched_recording
from fast_bvh import FastBVHLoader
from x2_data_contract import P,JOINTS,FIELDS,FPS,convert,KinematicQC,PackedWriter

def sources(folder,archive,max_motions,done):
 count=0
 if folder:
  for f in sorted(Path(folder).rglob('*.bvh')):
   name=f.relative_to(folder).as_posix();count+=1
   if name not in done:yield name,f.read_bytes()
   if max_motions and count>=max_motions:return
 else:
  info=json.loads((P/'records/source_download.json').read_text());assert info['status']=='verified'
  assert info['sha256']=='0c1fd91628d2644d0d7c0b735ae64faa5fa79834280bc1ce7860a871e55f912c'
  with tarfile.open(archive,'r|gz',bufsize=1024*1024) as tf:
   for m in tf:
    if not m.isfile() or PurePosixPath(m.name).suffix.lower()!='.bvh':continue
    count+=1
    if m.name not in done:yield m.name,tf.extractfile(m).read()
    if max_motions and count>=max_motions:return

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--folder');ap.add_argument('--archive',default=str(P/'data/raw/seed/soma_uniform.tar.gz'));ap.add_argument('--out',required=True);ap.add_argument('--batch-size',type=int,default=32);ap.add_argument('--window-bytes',type=int,default=1500000000);ap.add_argument('--window',type=int,default=128);ap.add_argument('--max-motions',type=int,default=0);ap.add_argument('--max-length-ratio',type=float,default=1.5);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
 if not args.folder and not args.max_motions:(P/'records/full_process.pid').write_text(str(os.getpid()))
 stack_file=open(Path(args.out).parent/(Path(args.out).name+'_stack.log'),'a');faulthandler.register(signal.SIGUSR1,file=stack_file,all_threads=True)
 recording_profile=install_batched_recording()
 wp.init();wp.set_device('cuda:0');robot_registry.register_robots_path(str(P/'assets/robotics'))
 writer=PackedWriter(args.out,args.resume);done={x['source'] for x in writer.rows};qc=KinematicQC();pipeline=None;newton_names=None;loader=FastBVHLoader()
 converter=SpaceConverter(get_facing_direction_type_from_str('Mujoco')).transform(wp.transform_identity())
 stage=Path(args.out)/'.staging';stage.mkdir(exist_ok=True);started=time.time();processed_before=len(writer.rows);source_frames=0
 (Path(args.out)/'recipe.json').write_text(json.dumps({'arguments':vars(args),'target':'x2_ultra_v13','fps':FPS,'quaternion':'wxyz','world_axes':'x forward, y left, z up','positions':'metres','angles':'radians','velocities':'world linear/angular; joint rad/s','recenter':'subtract initial root XY only','raw_data_preserved':True,'qc_is_not_paper_filter':True,'model_profile':json.loads((P/'configs/x2_model_profile.json').read_text())},indent=2))
 def run(window):
  nonlocal pipeline,newton_names,source_frames
  window.sort(key=lambda r:r['frames'],reverse=True)
  batches=[];start=0
  while start<len(window):
   end=min(start+args.batch_size,len(window))
   while end>start+1 and window[end-1]['frames']<window[start]['frames']/args.max_length_ratio:end-=1
   batches.append(window[start:end]);start=end
  for batch in batches:
   animations=[];valid=[];items=[];capture=io.StringIO();batch_start=time.time();load_end=pre_end=ik_end=batch_start
   with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(capture):
    for row in batch:
     try:
      skeleton,animation=loader.load(row['path'],None if pipeline is None else pipeline.human_robot_scaler.skeleton)
      if pipeline is None:
       pipeline=SomaRetargetingPipeline(skeleton,'soma','x2_ultra_v13');newton_names=newton_utils.get_filtered_joint_names(pipeline.robot_builder,[newton.JointType.REVOLUTE]);assert set(newton_names)==set(JOINTS)
      animations.append(animation);valid.append(row)
     except Exception as e:items.append((None,{k:v for k,v in row.items() if k!='path'}|{'status':'parse_failed','error':str(e)[:400]}))
    load_end=time.time()
    if animations:
     pipeline.clear();pipeline.add_input_motions(animations,[converter]*len(animations),True);pre_end=time.time();buffers=pipeline.execute();ik_end=time.time();assert len(buffers)==len(valid)
     for row,b in zip(valid,buffers):
      base={k:v for k,v in row.items() if k!='path'}
      try:
       a,meta=convert(b.data,b.sample_rate,newton_names);flags,metrics=qc.evaluate(a);base.update(meta,status='retargeted',qc_flags=flags,metrics=metrics);items.append((a,base));source_frames+=len(b.data)
      except Exception as e:items.append((None,base|{'status':'conversion_failed','error':str(e)[:400]}))
   writer.commit(items)
   elapsed=time.time()-started;progress={'state':'running','batch_size':len(batch),'padding_efficiency':round(sum(r['frames'] for r in batch)/max(1,len(batch)*max(r['frames'] for r in batch)),3),'last_batch_timing':{'load':round(load_end-batch_start,3),'preprocess':round(pre_end-load_end,3),'ik':round(ik_end-pre_end,3),'qc_pack':round(time.time()-ik_end,3)},'seen':len(writer.rows),'retargeted':sum(x.get('status')=='retargeted' for x in writer.rows),'frames':writer.frames,'session_seconds':round(elapsed,2),'session_motions':len(writer.rows)-processed_before,'source_frames_session':source_frames,'motions_per_second':round((len(writer.rows)-processed_before)/max(elapsed,1),5),'free_gib':round(shutil.disk_usage(P).free/1024**3,2)}
   (Path(args.out)/'status.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
   for row in batch:Path(row['path']).unlink(missing_ok=True)
   if shutil.disk_usage(P).free<3*1024**3:raise RuntimeError('Less than 3 GiB disk free; checkpoint saved')
 windows=queue.Queue(maxsize=1);permits=threading.Semaphore(2);stop=threading.Event()
 def produce():
  window=[];window_bytes=0;permits.acquire()
  try:
   for name,body in sources(args.folder,args.archive,args.max_motions,done):
    if stop.is_set():return
    if window and window_bytes+len(body)>args.window_bytes:windows.put(window);window=[];window_bytes=0;permits.acquire()
    digest=hashlib.sha256(body).hexdigest();f=stage/(hashlib.sha1(name.encode()).hexdigest()+'.bvh');f.write_bytes(body);m=re.search(rb'Frames:\s*(\d+)',body);frames=int(m.group(1)) if m else 0
    window.append({'source':name,'source_sha256':digest,'source_bytes':len(body),'frames':frames,'path':str(f)})
    window_bytes += len(body)
    if len(window)>=args.window:windows.put(window);window=[];window_bytes=0;permits.acquire()
   if window:windows.put(window)
   else:permits.release()
   windows.put(None)
  except BaseException as e:windows.put(e)
 producer=threading.Thread(target=produce,daemon=True);producer.start()
 try:
  while True:
   window=windows.get()
   if window is None:break
   if isinstance(window,BaseException):raise window
   run(window);permits.release()
  writer.finish();rows=writer.rows;good=[r for r in rows if r.get('status')=='retargeted'];flags=Counter(x for r in good for x in r['qc_flags']);status=Counter(r['status'] for r in rows)
  summary={'state':'completed','full_archive':not args.folder and not args.max_motions,'source_motions':len(rows),'retargeted_motions':len(good),'failed_motions':len(rows)-len(good),'training_candidates':sum(not r['qc_flags'] for r in good),'frames_50hz':writer.frames,'duration_hours':writer.frames/FPS/3600,'session_seconds':time.time()-started,'status_counts':dict(status),'qc_flag_counts':dict(flags),'scope':'kinematic retargeting only; no RL training or physical tracking validation'}
  (Path(args.out)/'manifest_summary.json').write_text(json.dumps(summary,indent=2));(Path(args.out)/'status.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
 except BaseException as e:
  stop.set();permits.release()
  state={'state':'failed','error':type(e).__name__+': '+str(e),'seen':len(writer.rows),'frames':writer.frames,'resume_command':f'--out {args.out} --resume'};(Path(args.out)/'status.json').write_text(json.dumps(state,indent=2));raise
if __name__=='__main__':main()
