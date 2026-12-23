import sys,json,hashlib
from pathlib import Path
import numpy as np
from support import ROOT, OUT, CACHE, read, sha, file
CACHE.mkdir(parents=True, exist_ok=True)
bins=np.random.default_rng(20261217).permutation(np.arange(1,55)).reshape(6,9)
splits={}
for f in range(6):
 test=sorted(bins[f].tolist());dev=sorted(bins[(f+1)%6].tolist())
 train=sorted(set(range(1,55))-set(test+dev))
 assert len(train)==36
 splits[f+1]=dict(train=train,dev=dev,test=test)
assert json.loads(json.dumps(splits)) == read(ROOT/'configs/folds.json')
records=[];xx=[];yy=[];cal=[]
for i in range(1,55):
 folder=OUT/'filtered'
 for session in (1,2):
  f=folder/f'subj{i:02d}_sess{session}_train.npz'
  meta=read(f.with_suffix('.json'))

  assert sha(f)==meta['cache_sha256']
  with np.load(f) as a:
   x=a['x'];y=a['y'];ch=a['ch_names'].tolist()
  if not records:channels=ch
  assert ch==channels and x.shape==(100,62,400) and set(y)=={0,1} and np.isfinite(x).all()
  if session==1:
   mu=x[:40].mean((0,2),keepdims=True);sd=x[:40].std((0,2),keepdims=True).clip(1e-6)
  z=((x-mu)/sd).astype(np.float32)
  if session==1:cal.append(z[:40])
  xx.append(np.clip(np.rint(z*4096),-32767,32767).astype(np.int16))
  yy.append(y.astype('int64'))
  records.append((i,session,sha(f)))
assert len(records)==108
for name,v in [('x',np.stack(xx).reshape(54,200,62,400)),('y',np.stack(yy).reshape(54,200)),('cal',np.stack(cal))]:
 np.save(CACHE/(name+'.npy'),v)
file(CACHE/'dataset.json',json.dumps(dict(records=records,channels=channels,files={k:sha(CACHE/(k+'.npy')) for k in ['x','y','cal']}),indent=2))
print('verified',len(records))
