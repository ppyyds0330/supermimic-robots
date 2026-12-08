"""Finalize cloud artifacts; never shuts down on validation failure."""
from pathlib import Path
import subprocess,json,hashlib,shutil,os,sys,time,zipfile
from datetime import datetime,timezone
P=Path(__file__).resolve().parents[1]
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 for script in ['validate_full_dataset.py','render_samples.py']:
  subprocess.run([sys.executable,str(P/'scripts'/script)],check=True)
 validation=json.loads((P/'records/full_validation.json').read_text());assert validation['status']=='passed' and validation['validated_motions']==142220
 cleanup=[]
 for relative in ['data/retargeted/source128','data/retargeted/source512','data/contract_check','data/contract_check_2','data/preview_smoke','data/pilot_csv']:
  q=(P/relative).resolve();assert q.is_relative_to(P/'data') and 'x2_bones_all_50hz' not in str(q)
  if q.exists():shutil.rmtree(q);cleanup.append(relative)
 q=P/'data/packed/x2_bones_all_50hz/.staging'
 if q.exists():assert not any(q.iterdir());q.rmdir()
 model=json.loads((P/'records/x2_model_source.json').read_text());allowed={P/x['path'] for x in model['files']}
 for f in (P/'assets/X2_URDF-v1.3.0').rglob('*'):
  if f.is_file() and f not in allowed:f.unlink();cleanup.append(str(f.relative_to(P)))
 for x in model['files']:assert sha(P/x['path'])==x['sha256']
 (P/'records/delivery_cleanup.json').write_text(json.dumps(cleanup,indent=2))
 r=subprocess.run([str(P/'.tools/uv'),'pip','freeze','--python',sys.executable],check=True,capture_output=True,text=True);(P/'records/environment_freeze.txt').write_text(r.stdout)
 for f in (P/'data/samples').glob('*.npz'):
  with zipfile.ZipFile(f) as z:assert z.testzip() is None
 import imageio_ffmpeg
 video=P/'data/samples/x2_bones_reference_preview.mp4';subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(video),'-f','null','-'],check=True)
 exclude={'DELIVERY_SHA256.json','READY.json','records/finalize.log','records/watch_completion.log','records/shutdown_requested.json','records/finalizer_status.json'};files={}
 candidates=[P/'README_zh.md']
 for directory in ['assets','configs','scripts','records','data','vendor/soma-retargeter']:
  for root,dirs,names in os.walk(P/directory):
   dirs[:]=[d for d in dirs if d not in {'.venv','.cache','__pycache__','.staging','.git'}]
   candidates.extend(Path(root)/name for name in names)
 baseline=json.loads((P/'records/dataset_sha256.json').read_text());source=json.loads((P/'records/source_download.json').read_text())
 for f in sorted(set(candidates)):
  relative=str(f.relative_to(P))
  if relative in exclude or f.is_symlink():continue
  digest=sha(f)
  if relative in baseline:assert digest==baseline[relative]['sha256']
  if relative=='data/raw/seed/soma_uniform.tar.gz':assert digest==source['sha256']
  files[relative]={'bytes':f.stat().st_size,'sha256':digest}
 (P/'DELIVERY_SHA256.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'files':files},indent=2))
 ready={'status':'complete','motions':validation['validated_motions'],'frames':validation['validated_frames'],'duration_hours':validation['duration_hours'],'kinematic_candidates':validation['conservative_kinematic_candidates'],'qc_flag_counts':validation['qc_flag_counts'],'hashed_files':len(files),'hashed_bytes':sum(v['bytes'] for v in files.values()),'no_rl_training_started':True,'no_local_data_downloads':True,'finished_utc':datetime.now(timezone.utc).isoformat()};(P/'READY.json').write_text(json.dumps(ready,indent=2));os.sync();print('PROJECT_READY',json.dumps(ready),flush=True)
if __name__=='__main__':main()
