"""Export one packed clip as a self-describing NPZ without loading the whole library."""
from pathlib import Path
import argparse,json
import numpy as np
from x2_data_contract import P,FIELDS,JOINTS,FPS

def export(index,output,data=None):
 d=Path(data) if data else P/'data/packed/x2_bones_all_50hz';ends=np.load(d/'motion_ends.npy',mmap_mode='r');assert 0<=index<len(ends);start=0 if index==0 else int(ends[index-1]);end=int(ends[index]);names=json.loads((d/'motion_names.json').read_text());a={k:np.array(np.load(d/(k+'.npy'),mmap_mode='r')[start:end]) for k in FIELDS};output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,**a,fps=np.float32(FPS),joint_names=np.asarray(JOINTS),motion_name=np.asarray(names[index]));return a,names[index]
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);ap.add_argument('--output',required=True);ap.add_argument('--data');args=ap.parse_args();a,name=export(args.index,args.output,args.data);print(name,len(a['joint_pos']),args.output)
