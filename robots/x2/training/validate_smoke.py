from pathlib import Path
import hashlib,json,statistics
import numpy as np,torch,onnxruntime as ort
from train_paper import assert_finite_tree
P=Path(__file__).resolve().parents[1];RUN=P/'local_artifacts/runs/smoke_paper_4096'
result=json.loads((RUN/'result.json').read_text());assert result['status']=='smoke_passed' and result['collection_steps']==501
assert result['wm_updates']==result['policy_updates']==198
hashes={}
for name in ['world_model.pt','actor.pt','critic.pt','optimizers_rng.pt']:
 f=RUN/'final'/name;value=torch.load(f,map_location='cpu',weights_only=False);assert_finite_tree(value);hashes[name]=hashlib.file_digest(f.open('rb'),'sha256').hexdigest();del value
session=ort.InferenceSession(str(RUN/'final/actor_only.onnx'),providers=['CPUExecutionProvider'])
assert [(v.name,v.shape) for v in session.get_inputs()]==[('obs',[1,1570])]
rng=np.random.default_rng(829)
for i in range(20):
 out=session.run(None,{'obs':rng.normal(0,.1,(1,1570)).astype(np.float32)})
 assert out[0].shape==(1,29) and np.isfinite(out[0]).all()
rows=[json.loads(x) for x in (RUN/'metrics.jsonl').read_text().splitlines()]
assert len(rows)==396
for row in rows:assert np.isfinite(list(row['metrics'].values())).all()
times=json.loads((RUN/'iteration_timings.json').read_text());steady=statistics.mean(times[-300:]);duration=steady*320000
report=dict(status='passed',vector_steps=501,world_model_updates=198,policy_updates=198,all_update_metrics_finite=True,checkpoint_cpu_readback_finite=True,checkpoint_hashes=hashes,onnx_random_input_checks=20,onnx_inputs={'obs':[1,1570]},onnx_actions=[1,29],steady_iterations_per_second=1/steady,steady_iteration_seconds=steady,projected_training_seconds=duration,projected_training_hours=duration/3600,recommended_time_budget_hours=[17,19],smoke_wall_seconds=result['elapsed_seconds'],peak_reserved_gib=result['torch_peak_reserved_bytes']/1024**3,first_policy_gradient=next(r['metrics']['Policy/grad_norm'] for r in rows if r['kind']=='policy'),last_policy_gradient=rows[-1]['metrics'].get('Policy/grad_norm'),first_wm_state_loss=rows[0]['metrics']['Loss/state'],last_wm_state_loss=[r['metrics']['Loss/state'] for r in rows if r['kind']=='wm'][-1])
(P/'local_artifacts/records').mkdir(parents=True,exist_ok=True)
(P/'local_artifacts/records/smoke_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
