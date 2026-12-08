from pathlib import Path
import json,shutil
P=Path(__file__).resolve().parents[1];D=P/'data/packed/x2_bones_all_50hz'
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
s=read(D/'status.json');p=read(D/'progress.json');r=read(P/'READY.json')
print('STATE',s.get('state','starting'))
print('COUNTS',p.get('seen',0),p.get('retargeted',0),p.get('frames',0))
print('FREE_GIB',round(shutil.disk_usage(P).free/1024**3,2))
print('STAGE_GIB',round(sum(f.stat().st_size for f in (D/'.staging').glob('*.bvh') if f.exists())/1024**3,3))
if r:
 for k in ['motions','frames','duration_hours','kinematic_candidates','hashed_files','hashed_bytes','finished_utc']:print('READY_'+k.upper(),r[k])
 for k,v in r.get('qc_flag_counts',{}).items():print('QC',k,v)
 e=read(P/'records/sample_exports.json');print('VIDEO_FRAMES',e.get('video_frames',0));print('SAMPLES',len(e.get('samples',[])))
i=read(P/'records/shutdown_requested.json')
if i:print('SHUTDOWN_AT',i['planned_shutdown_utc'])
w=(P/'records/watch_completion.log').read_text() if (P/'records/watch_completion.log').exists() else ''
if 'Traceback' in w:
 print('ALERT FINALIZER_ERROR');print((P/'records/finalize.log').read_text()[-1000:] if (P/'records/finalize.log').exists() else w[-1000:])
if s.get('state')=='failed' or p.get('seen',0)>p.get('retargeted',0) or s.get('failed_motions',0):print('ALERT RETARGET_FAILURE');print((P/'records/full_retarget.log').read_text()[-1200:])
print('PROBE_DONE')