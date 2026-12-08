"""Finalize and shut down only after the complete cloud retargeting passes validation."""
from pathlib import Path
import sys,time,json,subprocess,os,socket,argparse
from datetime import datetime,timezone,timedelta
P=Path(__file__).resolve().parents[1];D=P/'data/packed/x2_bones_all_50hz'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--shutdown',action='store_true');ap.add_argument('--shutdown-delay',type=int,default=120);args=ap.parse_args()
 while True:
  try:s=json.loads((D/'status.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):s={}
  if s.get('state')=='failed':raise RuntimeError('Retargeting failed; container kept running for diagnosis')
  if s.get('state')=='completed':
   assert s['full_archive'] and s['source_motions']==142220 and s['failed_motions']==0
   pid=int((P/'records/full_process.pid').read_text())
   while Path(f'/proc/{pid}/cmdline').exists() and b'retarget_bones_x2.py' in Path(f'/proc/{pid}/cmdline').read_bytes():time.sleep(2)
   break
  time.sleep(20)
 with (P/'records/finalize.log').open('w') as f:subprocess.run([sys.executable,str(P/'scripts/finalize_project.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
 ready=json.loads((P/'READY.json').read_text());assert ready['status']=='complete' and ready['motions']==142220
 print('ALL_ARTIFACTS_VERIFIED',json.dumps(ready),flush=True)
 if not args.shutdown:return
 now=datetime.now(timezone.utc);intent={'authorization':'User explicitly requested shutdown after this task completes','hostname':socket.gethostname(),'verified_ready':ready,'requested_utc':now.isoformat(),'planned_shutdown_utc':(now+timedelta(seconds=args.shutdown_delay)).isoformat(),'command':'/usr/bin/shutdown','release_instance':False};(P/'records/shutdown_requested.json').write_text(json.dumps(intent,indent=2));os.sync()
 for _ in range(max(1,args.shutdown_delay//5)):
  if (P/'records/cancel_shutdown').exists():print('SHUTDOWN_CANCELED',flush=True);return
  time.sleep(5)
 os.sync();print('EXECUTING_AUTHORIZED_SHUTDOWN',flush=True);subprocess.run(['/bin/bash','/usr/bin/shutdown'],check=True)
if __name__=='__main__':main()
