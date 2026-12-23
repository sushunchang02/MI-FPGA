"""VC707 frame codec and DDR transport. Caller supplies an open serial port."""
import numpy as np
import zlib, struct, time
def power(k):
 e=k>>11;b=k&2047
 return (b-2048 if b>=1024 else b)*2.**(e-32 if e>=16 else e)
def decode(b,i,lab):
 off=0 if lab>=3 else 3044
 assert len(b)==(3407-off)*4,(len(b),i)
 assert (zlib.crc32(b[:-4],0xffffffff)^0xffffffff)==int.from_bytes(b[-4:],'little'),('CRC',i)
 u=np.frombuffer(b,'<u4')
 k=3072-off
 magic,idx,c,x,rd,wr,wread,rread,ww,rw,other,y=map(int,u[k:k+12])
 assert (magic,idx,y)==(0x45454731,i,lab),(hex(magic),idx,i,y,lab)
 if lab>=3:
  s=u[:3072].view('<f4').copy()
  assert np.isfinite(s).all() and np.max(np.abs(s[:1280]))<=127 and np.max(np.abs(s[1280:2560]))<256
  assert np.array_equal(s[:2560],np.rint(s[:2560]))
  return s
 z=u[3044-off:3046-off].view('<f4')
 assert c>0 and x>0 and wr==ww+rw+other and np.isfinite(z).all()
 if lab==2:assert ww==rw==0 and other==2,(ww,rw,other)
 v=u[k+12:-1].view('<u8');meta=int(v[0]);n=(meta>>32)&255
 mj=idle=None
 if (meta>>46)==8 and ((meta>>40)&63)==32 and ((meta>>16)&65535)==0 and .95<(meta&65535)/4096<1.05 and 5<=n<=128:
  tm=(v[1:n+1]>>16).astype('i8')+39000
  p=np.array([power(int(a)&65535) for a in v[1:n+1]])
  base=float(np.mean([power(int(a)) for a in v[129:]]))
  if np.all(np.diff(tm)==312500) and tm[0]<420000 and 0<c-tm[-1]<420000 and np.all((p>0)&(p<40)) and 0<base<40:
   mj=float((p[0]*tm[0]+p[-1]*(c-tm[-1])+np.sum((p[:-1]+p[1:])*np.diff(tm)/2))/125000);idle=base
 return [i,float(z[0]),float(z[1]),c,x,rd,wr,wread,rread,ww,rw,other,mj,idle]
def exchange(port,i,lab,payload=b''):
 cmd=bytes([161+lab])+payload
 if lab!=4:cmd+=struct.pack('<I',zlib.crc32(cmd))
 assert port.write(cmd)==len(cmd);port.flush()
 b=port.read(4*(3407 if lab>=3 else 363))
 return decode(b,i,lab),b
def restore(p,i,state):
 v,b=exchange(p,i,3,state.astype('<f4').tobytes()+struct.pack('<I',i))
 assert v.tobytes()==state.tobytes(),('restore',i)
def compare(a,b):
 bad=np.flatnonzero(~np.isclose(a,b,atol=1e-5,rtol=1e-6))
 if len(bad):raise ValueError((bad[:6],a[bad[:6]],b[bad[:6]]))
class Cached:
 def __init__(self,p,X):
  self.port=p;self.slots={v.tobytes():i for i,v in enumerate(X)}
  self.present=set();self.stats=[];self.last=None
 def write(self,pkt):
  if pkt[0] not in [161,162,163]:return self.port.write(pkt)
  assert len(pkt)==24867
  key=self.slots[pkt[1:-4]];hit=key in self.present
  frame=bytes([(0xd1 if hit else 0xc1)+pkt[0]-161])+struct.pack('<H',key)+(pkt[-4:] if hit else pkt[1:])
  self.last=(key,int(hit),len(frame))
  self.t0=time.monotonic()
  assert self.port.write(frame)==len(frame)
  self.present.add(key)
  return len(pkt)
 def read(self,n):
  b=self.port.read(n)
  if n==1452:
   self.stats.append([*self.last,time.monotonic()-self.t0])
  return b
 def flush(self):self.port.flush()
