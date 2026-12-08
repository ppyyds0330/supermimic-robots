"""Evaluate all retained training clips, once, from exact reference starts."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np,torch
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import build_world_model,build_actor
from supermimic.scripts.train_utils import create_env,setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from x2_env import ROOT,env_cfg
from train_paper import build_cfg,write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',default='paper_full_320k');p.add_argument('--num-envs',type=int,default=2048);p.add_argument('--max-clips',type=int);p.add_argument('--output',default='evaluation_full_dataset');args=p.parse_args()
 torch.set_num_threads(8);torch.manual_seed(0);np.random.seed(0);device=setup_device('cuda:0')
 run=ROOT/'local_artifacts'/'runs'/args.run;out=run/args.output;out.mkdir(exist_ok=False);t=time.monotonic()
 source=ROOT/'data/packed/x2_bones_paper_50hz';names=json.loads((source/'motion_names.json').read_text());ends=np.load(source/'motion_ends.npy');starts=np.r_[0,ends[:-1]];lengths=ends-starts
 total=min(len(names),args.max_clips or len(names));n=min(args.num_envs,total)
 cfg=env_cfg(play=True,num_envs=n,seed=0);cfg.auto_reset=False;cfg.episode_length_s=10000.
 env=create_env(cfg,n,device);raw=env.unwrapped;cmd=raw.command_manager.get_term('motion');robot=raw.scene['robot']
 rcfg=build_cfg(json.loads((ROOT/'training/paper_config.json').read_text()),320000,args.run)
 wm=build_world_model(rcfg,env,device);wm.load_bundle(torch.load(run/'final/world_model.pt',map_location=device,weights_only=True))
 actor=build_actor(rcfg,wm,device);actor.load_state_dict(torch.load(run/'final/actor.pt',map_location=device,weights_only=True));actor.eval()
 active=torch.zeros(n,dtype=torch.bool,device=device);clip_ids=torch.full((n,),-1,dtype=torch.long,device=device);counts=torch.zeros(n,dtype=torch.long,device=device);stats=torch.zeros(n,5,device=device,dtype=torch.float64)
 history=torch.zeros(n,10,93,device=device);next_clip=0;completed=0;successes=0;tracked=0;weighted_errors=np.zeros(4);next_report=0
 all_lengths=torch.tensor(lengths[:total],device=device);all_starts=torch.tensor(starts[:total],device=device)
 def assign(ids):
  nonlocal next_clip
  raw.reset(env_ids=ids)
  available=min(len(ids),total-next_clip)
  if not available:return env.get_observations()
  ids=ids[:available];c=torch.arange(next_clip,next_clip+available,device=device);next_clip+=available
  cmd.set_time_steps(ids,all_starts[c])
  cmd._write_reference_state_to_sim(ids,cmd.body_pos_w[ids,0],cmd.body_quat_w[ids,0],cmd.body_lin_vel_w[ids,0],cmd.body_ang_vel_w[ids,0],cmd.joint_pos[ids],cmd.joint_vel[ids])
  raw.scene.write_data_to_sim();raw.sim.forward();raw.sim.sense();cmd.update_relative_body_poses()
  raw.obs_buf=raw.observation_manager.compute(update_history=True)
  clip_ids[ids]=c;counts[ids]=0;stats[ids]=0;active[ids]=True
  fresh=env.get_observations();history[ids]=fresh['actor'][ids,None,:].expand(-1,10,-1)
  return fresh
 obs=assign(torch.arange(n,device=device))
 fields=['index','source','reference_frames','tracked_transitions','complete_without_physical_termination','mean_root_xy_m','joint_rmse_rad','global_body_mpjpe_m','root_relative_body_mpjpe_m','termination_terms']
 with (out/'clips.csv').open('w',newline='') as stream,torch.inference_mode():
  writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
  while active.any().item():
   goal=extract_actor_goal(obs['goal']);actions=actor(build_actor_obs_td({'motion':goal},history))
   if not torch.isfinite(actions[active]).all().item():raise FloatingPointError('Nonfinite actor output')
   actual=cmd.robot_anchor_pos_w;target=cmd.anchor_pos_w
   rootxy=(actual[:,:2]-target[:,:2]).norm(dim=-1)
   qerr=(robot.data.joint_pos-cmd.joint_pos).square().mean(dim=-1)
   bp=cmd.robot_body_pos_w;ref=cmd.body_pos_w
   body=(bp-ref).norm(dim=-1).mean(dim=-1)
   relative=((bp-actual[:,None,:])-(ref-target[:,None,:])).norm(dim=-1).mean(dim=-1)
   stats[:,:4]+=torch.stack([rootxy,qerr,body,relative],dim=-1)*active[:,None];stats[:,4]+=active
   actions[~active]=0
   obs,_,done,_=env.step(actions);counts+=active
   history=torch.cat([history[:,1:],obs['actor'][:,None,:]],dim=1)
   physical=raw.termination_manager.terminated.bool();complete=counts>=all_lengths[clip_ids.clamp(min=0)]-1
   finish=active&(done.bool()|complete)
   ids=torch.nonzero(finish).squeeze(-1)
   if len(ids):
    batch=torch.cat([clip_ids[ids,None],counts[ids,None],stats[ids],(complete[ids]&~physical[ids])[:,None]],dim=1).cpu().numpy()
    terms={k:raw.termination_manager.get_term(k)[ids].cpu().numpy() for k in raw.termination_manager.active_terms}
    for j,row in enumerate(batch):
     ci,steps=int(row[0]),int(row[1]);sums=row[2:6];frames=max(row[6],1);ok=bool(row[7]);successes+=ok;tracked+=steps;weighted_errors+=sums
     writer.writerow(dict(index=ci,source=names[ci],reference_frames=int(lengths[ci]),tracked_transitions=steps,complete_without_physical_termination=int(ok),mean_root_xy_m=sums[0]/frames,joint_rmse_rad=np.sqrt(sums[1]/frames),global_body_mpjpe_m=sums[2]/frames,root_relative_body_mpjpe_m=sums[3]/frames,termination_terms='|'.join(k for k,v in terms.items() if v[j])))
    completed+=len(ids);active[ids]=False
   reset_ids=torch.nonzero(finish|done.bool()).squeeze(-1)
   if len(reset_ids):obs=assign(reset_ids)
   if completed>=next_report or completed==total:
    stream.flush();report=dict(status='running',clips_completed=completed,total_clips=total,complete_without_physical_termination=successes,tracked_transitions=tracked,elapsed_seconds=time.monotonic()-t,scope='Retained training-library clips; nominal physics; exact reference starts; no held-out claim')
    write_json(out/'progress.json',report);print('CORPUS_PROGRESS',json.dumps(report),flush=True);next_report=completed+1000
 env.close()
 report.update(status='completed',success_rate=successes/total,expected_reference_transitions=int((lengths[:total]-1).sum()),mean_root_xy_m=weighted_errors[0]/max(tracked,1),joint_rmse_rad=float(np.sqrt(weighted_errors[1]/max(tracked,1))),global_body_mpjpe_m=weighted_errors[2]/max(tracked,1),root_relative_body_mpjpe_m=weighted_errors[3]/max(tracked,1),elapsed_seconds=time.monotonic()-t)
 write_json(out/'result.json',report);print('CORPUS_COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
