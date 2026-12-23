# Adapted from the BNCI training-record loader. The threefold wrapper is reconstructed.
import sys
from support import CACHE
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfilt,resample_poly

def prepare(fold):
 records=[]
 root=Path(sys.argv[1])
 group='2b'
 def add(s,a,y):
  assert a.shape[1:]==(3,200) and np.isfinite(a).all()
  records.append((s,a,np.asarray(y,dtype=np.int64)))
 for s in range(1,10):
  f=root/f'B{s:02d}T.mat'
  runs=np.atleast_1d(loadmat(f,struct_as_record=False,squeeze_me=True)['data'])
  for r in (runs if group.startswith('2a') else runs[:2]):
   if not np.size(r.trial):continue
   assert int(r.fs)==250 and list(r.classes[:2])==['left hand','right hand']
   n,offset,length=(22,500,1000) if group.startswith('2a') else (3,875,500)
   z=sosfilt(butter(4,[8,30],btype='bandpass',fs=250,output='sos'),r.X[:,:n],axis=0)
   use=r.y<=(4 if group=='2a4' else 2)
   x=np.stack([z[i:i+length].T for i in (r.trial[use].astype(int)-1+offset)])
   add(s,resample_poly(x,2,5,axis=-1),r.y[use].astype(int)-1)
 test=set(range(3*fold-2,3*fold+1))
 train=np.concatenate([a for s,a,y in records if s not in test])
 mu=train.mean((0,2),keepdims=True);sd=train.std((0,2),keepdims=True);assert sd.min()>0
 data={}
 for is_train,xx,yy in [(True,'x','y'),(False,'v','vy')]:
  rec=[(s,a,y) for s,a,y in records if (s not in test)==is_train]
  a=np.concatenate([a for s,a,y in rec])
  y=np.concatenate([y for s,a,y in rec])
  z=np.clip(np.rint((a-mu)/sd*4096),-32767,32767).astype(np.int16)
  data[xx]=z
  data[yy]=y
  data[xx+'id']=np.concatenate([np.full(len(y),s) for s,a,y in rec])
  data[xx+'start']=np.cumsum([0]+[len(y) for s,a,y in rec[:-1]])

 CACHE.mkdir(exist_ok=True,parents=True)
 np.savez(CACHE/f'iv2b_{fold}.npz',**data)
if __name__=='__main__':
 for fold in (1,2,3):prepare(fold)
