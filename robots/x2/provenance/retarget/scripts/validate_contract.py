import tempfile,shutil,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from x2_data_contract import *
profile=json.loads((P/'configs/x2_model_profile.json').read_text());names=profile['newton_order'];t=np.arange(121)/120;raw=np.zeros((len(t),36));raw[:,0]=t;raw[:,2]=.6753202677;raw[:,3:7]=Rotation.from_rotvec(np.column_stack([t*0,t*0,.2*t])).as_quat();raw[:,7+names.index('left_elbow_joint')]=-.5
arrays,meta=convert(raw,120,names);assert len(arrays['joint_pos'])==51
assert np.max(np.abs(arrays['root_lin_vel_w']-[1,0,0]))<1e-5
assert np.max(np.abs(arrays['root_ang_vel_w']-[0,0,.2]))<1e-5
qc=KinematicQC();flags,metrics=qc.evaluate(arrays);assert metrics['joint_position_violation_rad']<1e-6
out=P/'data/contract_check';out.mkdir(exist_ok=True)
writer=PackedWriter(out);writer.commit([(arrays,{'source':'synthetic','status':'retargeted','qc_flags':flags})])
for f in writer.files.values():f.close()
# Simulate uncommitted append; resume must truncate it using the committed state.
with (out/'joint_pos.npy').open('ab') as f:f.write(b'12345678')
writer=PackedWriter(out,True);assert writer.frames==51;writer.finish()
for k,v in arrays.items():assert np.array_equal(np.load(out/(k+'.npy'),mmap_mode='r'),v)
assert np.load(out/'motion_ends.npy').tolist()==[51]
(P/'records/contract_validation.json').write_text(json.dumps({'status':'passed','frames':51,'linear_velocity_test':'1 m/s world X','angular_velocity_test':'.2 rad/s world Z','npy_roundtrip':'exact','resume_truncation':'passed','static_model_metrics':metrics,'static_qc_flags':flags},indent=2));print('CONTRACT_VALIDATION_PASSED',metrics,flush=True)
