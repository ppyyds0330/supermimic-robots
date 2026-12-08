import time,json,contextlib,io
import numpy as np,warp as wp
from x2_data_contract import P
from fast_bvh import FastBVHLoader
from soma_retargeter.robotics import robot_registry
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.utils.space_conversion_utils import SpaceConverter,get_facing_direction_type_from_str
from batched_recording import install
wp.init();wp.set_device('cuda:0');robot_registry.register_robots_path(str(P/'assets/robotics'));loader=FastBVHLoader();paths=list((P/'data/source_probe').glob('*.bvh'));s,a=loader.load(paths[0]);pipeline=SomaRetargetingPipeline(s,'soma','x2_ultra_v13');anims=[loader.load(f,s)[1] for f in paths];tx=SpaceConverter(get_facing_direction_type_from_str('Mujoco')).transform(wp.transform_identity());results=[]
for mode in ['original','batched']:
 if mode=='batched':profile=install()
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  pipeline.clear();pipeline.add_input_motions(anims,[tx]*len(anims),True);start=time.time();buffers=pipeline.execute();elapsed=time.time()-start
 results.append([np.array(b.data,copy=True) for b in buffers]);print(mode,elapsed,flush=True)
deltas=[float(np.max(np.abs(a-b))) for a,b in zip(*results)];assert max(deltas)<1e-7,deltas
(P/'records/batched_recording_validation.json').write_text(json.dumps({'status':'passed','motions':len(anims),'max_coordinate_error':max(deltas),'profile':profile},indent=2));print('BATCHED_RECORDING_VERIFIED',max(deltas),flush=True)
