"""Equivalent batched GPU recording; the NVIDIA IK/contact solver is unchanged."""
import inspect,textwrap,hashlib,json
from pathlib import Path
import soma_retargeter.pipelines.soma_retargeting_pipeline as module
ORIGINAL=module.SomaRetargetingPipeline.execute

def install():
 s=textwrap.dedent(inspect.getsource(ORIGINAL));old='''    joint_q_frames_wp = [
        wp.empty(
            (len(self.input_targets[env]) - num_frames_to_remove, n_coords),
            dtype=wp.float32,
        )
        for env in range(num_envs)
    ]''';new='''    joint_q_frames_wp = wp.empty((self.max_frames-num_frames_to_remove, num_envs, n_coords), dtype=wp.float32)'''
 assert s.count(old)==1;s=s.replace(old,new)
 old='''            for env in range(num_envs):
                if frame > (len(self.input_targets[env])-1):
                    continue
                wp.copy(joint_q_frames_wp[env][frame - num_frames_to_remove], joint_q[env])'''
 assert s.count(old)==1;s=s.replace(old,'''            wp.copy(joint_q_frames_wp[frame - num_frames_to_remove], joint_q)''')
 old='''    for env in range(num_envs):
        self.joint_limit_clamper.apply(joint_q_frames_wp[env])

    return [CSVAnimationBuffer.create_from_raw_data(joint_q_frames_wp[i].numpy(), self.input_sample_rates[i])
        for i in range(num_envs)]'''
 new='''    self.joint_limit_clamper.apply(joint_q_frames_wp.reshape(((self.max_frames-num_frames_to_remove)*num_envs,n_coords)))
    frames_np=joint_q_frames_wp.numpy()
    return [CSVAnimationBuffer.create_from_raw_data(frames_np[:len(self.input_targets[i])-num_frames_to_remove,i,:], self.input_sample_rates[i]) for i in range(num_envs)]'''
 assert s.count(old)==1;s=s.replace(old,new);scope={};exec(compile(s,__file__,'exec'),module.__dict__,scope);module.SomaRetargetingPipeline.execute=scope['execute'];install_postprocess()
 return {'original_execute_sha256':hashlib.sha256(inspect.getsource(ORIGINAL).encode()).hexdigest(),'optimized_execute_sha256':hashlib.sha256(s.encode()).hexdigest(),'change':'Batch GPU coordinate recording and clamping; no IK/contact objective or trajectory change'}

POST_ORIGINAL=module.PostProcessPass.execute

def install_postprocess():
 """Cache the immutable source targets and the author's precomputed plant deltas."""
 def execute(self,frame):
  np=module.np
  if not hasattr(self,'_x2_cached_limb_targets'):
   end=max(len(t) for t in self._input_targets);dtype=self._env_limb_effector_tx.dtype;targets=np.empty((end,self._num_envs,len(self._limb_effector_indices),7),dtype=dtype)
   for env,source in enumerate(self._input_targets):
    n=len(source);raw=np.asarray(source[:,self._limb_effector_indices],dtype=dtype);corrected=raw.copy()
    if self._contact_processing_enabled and self._plant_blenders:
     blender=self._plant_blenders[env]
     if blender._precomputed_targets is not None and blender._precomputed_mask is not None:
      count=min(n,blender._num_frames);delta=blender._precomputed_targets[:count]-blender._original_feet[:count];mask=blender._precomputed_mask[:count]
      corrected[:count,0:2]=np.where(mask[...,None],raw[:count,0:2]+delta,raw[:count,0:2])
    targets[:n,env]=corrected
    if n<end:targets[n:,env]=raw[-1]
   self._x2_cached_limb_targets=targets
  self._limb_stabilizer.reset_state(self._joint_q)
  np.copyto(self._env_limb_effector_tx,self._x2_cached_limb_targets[frame])
  self._limb_stabilizer.solve(self._env_limb_effector_tx)
  module.wp.copy(self._joint_q,self._limb_stabilizer.current_state());module.wp.copy(self._model.joint_q,self._joint_q.flatten());module.newton.eval_fk(self._model,self._model.joint_q,self._model.joint_qd,self._state)
 module.PostProcessPass.execute=execute
