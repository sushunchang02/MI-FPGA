from pathlib import Path
import numpy as np,sys,ctypes as ct,hashlib,json,os,time
here=Path(__file__).resolve().parent
fpo_directory=os.add_dll_directory(os.environ['MI_FPO'])
src=Path(os.environ['MI_INPUTS'])
records=Path(os.environ['MI_RECORDS'])
def sha(b):return hashlib.sha256(b).hexdigest()
def load(m,libname=None):
 d=src/m
 h=records/'data'/m
 p=json.loads((h/'protocol.json').read_text())
 q=json.loads((h/'ddr_protocol.json').read_text())
 assert p['image']==q['original'] and p['steps']==128000
 for f,v in p['inputs'].items():assert sha((src/f).read_bytes())==v
 for k,f in [('code','core.cpp'),('fixture','fixture.bin'),('tcl','run.tcl')]:assert sha((d/f).read_bytes())==p['image']['hls'][k]
 state=np.fromfile(d/'fixture.bin','<f4',3072,offset=198896*3)
 assert sha(state.tobytes())==p['init']
 assert np.array_equal(state,np.array([int(i,16) for i in (d/'state.hex').read_text().split()],dtype='<u4').view('<f4'))
 X=np.memmap(src/'spikes.bin',mode='r',dtype='u1',shape=(9200,24862))
 Y=np.load(src/'labels.npy').astype('i4').ravel()
 O=np.load(src/'order.npy').astype('i4').ravel()
 assert O.size==128000 and O.min()==0 and O.max()==6399 and np.isin(Y[:6400],[0,1]).all()
 assert np.array_equal(np.unpackbits(X[O[:3]],bitorder='little'),np.fromfile(d/'fixture.bin','u1',198896*3))
 dll=ct.CDLL(str(here/((libname or m)+'.dll')))
 run=dll.runblock
 ptr=ct.c_void_p
 run.argtypes=[ptr,ptr,ptr,ptr,ct.c_int,ct.c_int,ptr];run.restype=None
 def block(s,start,seq=O,n=128):
  out=np.empty((n,6),'f')
  run(s.ctypes.data,X.ctypes.data,seq.ctypes.data,Y.ctypes.data,start,n,out.ctypes.data)
  return out
 return state,block,O,Y,h,q['bit']
if __name__=='__main__':
 m=sys.argv[1]
 assert m in ('pulse','bptt')
 s,block,O,Y,h,bit=load(m)
 for i in range(1000):
  out=block(s,i*128)
  with np.load(h/f'step{128*(i+1):06d}.npz') as z:
   assert int(z['done'])==128*(i+1)
   assert z['state'].astype('<f4').tobytes()==s.tobytes(), i
   rows=z['rows']
   assert rows[:,1:3].astype('<f4').tobytes()==out[:,:2].tobytes(), i
   np.testing.assert_array_equal(rows[:,9:11],out[:,2:4])
 print(m,'1000 checkpoints verified')
