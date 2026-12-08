"""Validate every packed frame and the complete source ID mapping before delivery."""
from pathlib import Path
import json,csv,hashlib,time
from collections import Counter
import numpy as np
from x2_data_contract import P,JOINTS,FIELDS,FPS,KinematicQC
D=P/'data/packed/x2_bones_all_50hz'
def main():
 summary=json.loads((D/'manifest_summary.json').read_text());assert summary['state']=='completed' and summary['full_archive'];assert summary['failed_motions']==0
 rows=[json.loads(x) for x in (D/'motions.jsonl').read_text().splitlines()];assert all(r['status']=='retargeted' for r in rows)
 metadata={}
 with (P/'data/raw/seed/metadata/seed_metadata_v004.csv').open(newline='') as f:
  for r in csv.DictReader(f):
   key=r['move_soma_uniform_path'];assert key not in metadata;metadata[key]={k:r[k] for k in ['filename','move_duration_frames','package','category','is_neutral','is_mirror','content_short_description','content_type_of_movement','content_body_position','content_props']}
 names=[r['source'] for r in rows];assert len(names)==len(set(names))==len(metadata)==142220
 missing=set(metadata)-set(names);extra=set(names)-set(metadata);assert not missing and not extra,(len(missing),len(extra))
 ends=np.load(D/'motion_ends.npy');assert ends.dtype==np.int64 and np.all(np.diff(ends)>0);assert ends.tolist()==[r['end'] for r in rows]
 starts=np.concatenate(([0],ends[:-1]));assert starts.tolist()==[r['start'] for r in rows];assert (ends-starts).tolist()==[r['frames'] for r in rows]
 assert json.loads((D/'joint_names.json').read_text())==JOINTS;assert json.loads((D/'motion_names.json').read_text())==names;assert float(np.load(D/'fps.npy'))==FPS
 total=int(ends[-1]);qc=KinematicQC();stats={};digests={};arrays={}
 for key,width in FIELDS.items():
  f=D/(key+'.npy');a=np.load(f,mmap_mode='r');assert a.shape==(total,width) and a.dtype==np.float32,(key,a.shape,a.dtype);arrays[key]=a;lo=float('inf');hi=-float('inf');worst=0.
  for start in range(0,total,131072):
   block=a[start:start+131072];assert np.isfinite(block).all(),(key,start);lo=min(lo,float(block.min()));hi=max(hi,float(block.max()))
   if key=='root_quat_w':worst=max(worst,float(np.max(np.abs(np.linalg.norm(block,axis=1)-1))))
   if key=='joint_pos':worst=max(worst,float(max((qc.lower-block).max(),(block-qc.upper).max(),0)))
  if key=='root_quat_w':assert worst<1e-5,worst
  if key=='joint_pos':assert worst<1e-4,worst
  stats[key]={'shape':list(a.shape),'dtype':str(a.dtype),'minimum':lo,'maximum':hi,'worst_invariant_error':worst}
  h=hashlib.sha256()
  with f.open('rb') as stream:
   for b in iter(lambda:stream.read(8*1024**2),b''):h.update(b)
  digests[str(f.relative_to(P))]={'bytes':f.stat().st_size,'sha256':h.hexdigest()}
 assert np.max(np.abs(arrays['root_pos_w'][starts,:2]))<1e-5
 flags=Counter(x for r in rows for x in r['qc_flags']);idx=np.load(D/'training_candidate_indices.npy');expected=np.array([i for i,r in enumerate(rows) if not r['qc_flags']],dtype=np.int64);assert np.array_equal(idx,expected)
 mismatches=[{'source':r['source'],'declared':metadata[r['source']]['move_duration_frames'],'actual':r['source_frames']} for r in rows if int(float(metadata[r['source']]['move_duration_frames']))!=r['source_frames']]
 with (D/'motion_metadata.jsonl').open('w') as f:
  for i,r in enumerate(rows):f.write(json.dumps({'index':i,'source':r['source'],**metadata[r['source']]},separators=(',',':'))+'\n')
 report={'status':'passed','validated_motions':len(rows),'validated_frames':total,'duration_hours':total/FPS/3600,'fields':stats,'qc_flag_counts':dict(flags),'conservative_kinematic_candidates':len(idx),'metadata_frame_count_mismatches':len(mismatches),'metadata_mismatch_examples':mismatches[:20],'validation_scope':'complete finite/quaternion/joint-limit/index/source-ID check; kinematic screening is not physical tracking validation','finished_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
 (P/'records/full_validation.json').write_text(json.dumps(report,indent=2));(P/'records/dataset_sha256.json').write_text(json.dumps(digests,indent=2));print('FULL_DATASET_VALIDATED',len(rows),total,flush=True)
if __name__=='__main__':main()
