"""Vectorized BVH text loading, using the unmodified NVIDIA Euler conversion kernel."""
import re,hashlib,time
from pathlib import Path
import numpy as np,warp as wp
from soma_retargeter.io import bvh as original
from soma_retargeter.animation.animation_buffer import AnimationBuffer
class FastBVHLoader:
 def __init__(self):self.cache={}
 def load(self,path,input_skeleton=None):
  body=Path(path).read_bytes();m=re.search(rb'MOTION\s+Frames:\s*(\d+)\s+Frame Time:\s*([0-9eE.+-]+)[ \t]*\r?\n',body)
  if m is None:raise ValueError('BVH motion header missing')
  n=int(m.group(1));fps=round(1/float(m.group(2)),2);key=hashlib.sha256(body[:m.start()]).hexdigest()
  if key not in self.cache:
   skeleton,root=original.BVHImporter().create_skeleton(path);layout=[];cursor=0
   def visit(j):
    nonlocal cursor
    pos=[cursor+i for i,x in enumerate(j.channels) if 'position' in x];rot=[cursor+i for i,x in enumerate(j.channels) if 'rotation' in x];cursor+=len(j.channels)
    layout.append((skeleton.joint_names.index(j.name),pos,rot,j.rotate_order))
    for child in j.children:visit(child)
   visit(root);assert len(layout)==skeleton.num_joints
   self.cache[key]=(skeleton,layout,cursor)
  skeleton,layout,ncols=self.cache[key];values=np.fromstring(body[m.end():],dtype=np.float32,sep=' ')
  if values.size!=n*ncols:raise ValueError(f'BVH channel count {values.size} != {n}*{ncols}')
  values=values.reshape(n,ncols);j=len(layout);positions=np.zeros((n,j,3),np.float32);rotations=np.zeros((n,j,3),np.float32);pflags=np.zeros((n,j),bool);rflags=np.zeros((n,j),bool);orders=np.zeros((j,3),np.int32);indices=[]
  for i,(index,pos,rot,order) in enumerate(layout):
   indices.append(index)
   if pos:assert len(pos)==3;positions[:,i]=values[:,pos];pflags[:,i]=True
   if rot:assert len(rot)==3;rotations[:,i]=values[:,rot];rflags[:,i]=True
   for a,c in enumerate(order):orders[i,a]='xyz'.index(c)
  out=wp.empty((n,j),dtype=wp.transform)
  wp.launch(original.wp_convert_frame_animation,dim=(n,j),inputs=[wp.array(skeleton.reference_local_transforms,dtype=wp.transform),wp.array(pflags,dtype=wp.bool),wp.array(rflags,dtype=wp.bool),wp.array(positions,dtype=wp.float32),wp.array(rotations,dtype=wp.float32),wp.array(indices,dtype=wp.int32),wp.array(orders,dtype=wp.int32)],outputs=[out])
  animation=AnimationBuffer(skeleton,n,fps,out.numpy())
  if input_skeleton is not None:
   if skeleton.joint_names==input_skeleton.joint_names and np.array_equal(skeleton.reference_local_transforms,input_skeleton.reference_local_transforms):animation.skeleton=input_skeleton;skeleton=input_skeleton
   else:animation=original.create_animation_buffer_for_skeleton(animation,input_skeleton);skeleton=input_skeleton
  return skeleton,animation
