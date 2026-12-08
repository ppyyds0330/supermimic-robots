"""Check nontrivial paper schedule/reset/proprio invariants independently."""
from pathlib import Path
import json,torch
from supermimic.runners.supermimic_runner import learning_rate_scale
from supermimic.runners.reset_sampling import ReturnSampler,ReturnSamplerCfg
from train_paper import goal_invariance_preflight
P=Path(__file__).resolve().parents[1]
assert learning_rate_scale(0,250000,.03)==1.
assert abs(learning_rate_scale(125000,250000,.03)-.515)<1e-12
assert learning_rate_scale(250000,250000,.03)==.03
assert learning_rate_scale(320000,250000,.03)==.03
sampler=ReturnSampler(ReturnSamplerCfg(),bin_count=6,frame_count=257,frames_per_bin=50,num_envs=4,max_step_reward=1.,device='cpu')
assert sampler._bins(torch.tensor([0,49,50,99,250,256])).tolist()==[0,0,1,1,5,5]
sampler.value.copy_(torch.tensor([1.,2.,3.,20.,30.,40.]))
f=torch.softmax(-sampler.cfg.steepness*sampler.value/sampler.v_max,dim=0)
d1=sampler._distribution();torch.testing.assert_close(d1,.5/6+.5*f)
sampler.value.copy_(sampler.value.flip(0));f2=torch.softmax(-sampler.cfg.steepness*sampler.value/sampler.v_max,dim=0)
d2=sampler._distribution();torch.testing.assert_close(d2,.5/6+.4*f2+.1*(f.double()+f2.double()).float()/2,atol=1e-6,rtol=1e-5)
report=dict(status='passed',schedule=[1.,.515,.03,.03],reset_boundary_bins=[0,0,1,1,5,5],historical_mixture_matches_paper=True,**goal_invariance_preflight())
(P/'local_artifacts/records').mkdir(parents=True,exist_ok=True)
(P/'local_artifacts/records/paper_contract_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
